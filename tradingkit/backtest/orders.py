"""
tradingkit.backtest.orders — strategies over several markets traded as an account would.

The strategy reads each market as Quotes on one timeline and returns routes: one Orders,
or several, such as both ways round a triangle. On a moment a route's `when` holds, its
legs are sent at once, priced at the quotes the strategy saw. They reach the exchange
`latency_ms` later and fill against the quotes in force then:

- an IOC limit order fills only if the price is still as good as the one it was sent at,
  a market order at whatever the price is by then;
- no more than the size at the best price fills, when the quotes carry sizes;
- each fill pays its market's fee, in the asset it receives;
- with starting balances given, a leg the account cannot pay for is cut to the balance;
  without them the account holds whatever the legs need, so only the trading is measured.

A cycle whose legs did not all fill is unwound: what it is left holding goes back into
`value_in` with market orders sent one latency later, at the bid or ask with fees. A
cycle's result is the change of every asset it touched, valued in `value_in` at the mid
prices of the moment it filled. Next to it is what it was expected to make at the prices
it was sent at: the difference is what latency and size cost.

With `concurrency="one"` one cycle is in flight at a time, the best scored route going
when several want to trade at once, as a bot reacting to each update does; with "each"
every route trades on its own. A route does not trade the same prices twice: the
liquidity at them went to the cycle before.

Two clocks: quotes carry the exchange's `time` and, from a bot's own record, `recv_time`,
when the bot received them. With `clock="recv"` the strategy decides on what had arrived
by each moment, every market at its own delay, while orders fill against the exchange's
quotes at the decision plus the latency: a window the bot saw only because one market's
feed was late does not pay. The two clocks are taken to be in sync.

A strategy that says which markets to trade together (a function returning Groups) is
given every market as a snapshot and run on each group it chooses, as a bot that picks
its triangles, or pairs, from the exchange's markets at the start does. Each group runs
on its own and only the moments it wants to trade are kept, so many markets fit in
memory; the groups share one account.

A window is a run of moments a route wants to trade without a break: how long it stayed
open, on the decision clock, is the most latency that could still have caught it. Each
window is reported with its best score and what became of it: filled, partial, missed,
or not tried because another cycle was in flight or its prices had traded. With
`latency_sweep_ms`, the same signals are traded again at each of those latencies.

replay_chunked() trades a bot's own cycles instead of a strategy's: each as the bot sent
it, its legs at its prices and amounts, reaching the exchange after the latency. What
those very orders would have made, and where they lose, needs nothing of the bot's rules.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import polars as pl

from tradingkit.script_api import (
    MarketInfo,
    Quotes,
    call_orders,
    call_pick,
    list_input,
    market_inputs,
    picker_name,
)

ORDER_TYPES = ("ioc_limit", "market")
CONCURRENCY = ("one", "each")
CLOCKS = ("exchange", "recv")
_QUOTE_COLUMNS = ("bid", "ask", "bid_qty", "ask_qty")
#: What became of a window, worst first: a window takes the best of its cycles.
WINDOW_STATUSES = ("not tried", "missed", "partial", "filled")


@dataclass
class Market:
    """What an input of the strategy trades: base and quote assets and the fee per fill."""

    symbol: str
    base: str
    quote: str
    fee_pct: float = 0.1
    exchange: str = ""


@dataclass
class OrderRules:
    latency_ms: float = 0.0
    order_type: str = "ioc_limit"
    #: Starting holdings by asset; None holds whatever the legs need.
    balances: dict[str, float] | None = None
    value_in: str = "USDT"
    #: A cycle whose legs did not all fill sells what it is left holding back into
    #: `value_in` with market orders, one latency later; off, leftovers are valued at mid.
    unwind: bool = True
    #: "one": one cycle in flight, the best scored route first; "each": routes on their own.
    concurrency: str = "one"
    #: "exchange": decide on the exchange's time; "recv": on when the quotes arrived.
    clock: str = "exchange"
    #: Units of the quotes' `time` in a second: 1e6 for microseconds.
    time_per_second: float = 1e6
    cycles_reported: int = 1000
    curve_points: int = 500
    #: The most groups of markets a strategy may choose to trade.
    max_groups: int = 2000
    #: A chunked backtest reads this many seconds of quotes at a time...
    chunk_s: float = 3600.0
    #: ...with this much before each chunk, for strategies that look back.
    warmup_s: float = 60.0
    #: Latencies to trade the same signals at again, to see what each costs.
    latency_sweep_ms: tuple[float, ...] = ()
    #: Windows listed one by one with their cycle, the best scored; every window counts in
    #: the totals.
    windows_reported: int = 5000
    #: Points of the curve of how long windows stayed open.
    lifetime_points: int = 60

    def __post_init__(self) -> None:
        if self.order_type not in ORDER_TYPES:
            raise ValueError(f"order_type is one of {', '.join(ORDER_TYPES)}")
        if self.concurrency not in CONCURRENCY:
            raise ValueError(f"concurrency is one of {', '.join(CONCURRENCY)}")
        if self.clock not in CLOCKS:
            raise ValueError(f"clock is one of {', '.join(CLOCKS)}")
        if self.latency_ms < 0:
            raise ValueError("latency_ms cannot be negative")
        sweep = self.latency_sweep_ms
        if isinstance(sweep, str):
            sweep = [v for v in sweep.replace(";", ",").split(",") if v.strip()]
        try:
            self.latency_sweep_ms = tuple(sorted({float(v) for v in (sweep or ())}))
        except (TypeError, ValueError):
            raise ValueError("latency_sweep_ms is a list of milliseconds") from None
        if any(v < 0 for v in self.latency_sweep_ms):
            raise ValueError("latency_sweep_ms cannot be negative")

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> OrderRules:
        known = {k: v for k, v in (values or {}).items() if k in cls.__dataclass_fields__ and v not in (None, "")}
        return cls(**known)


def quotes_frame(df: pl.DataFrame) -> pl.DataFrame:
    """`time`, `bid`, `ask`, their sizes and `recv_time` when known, one row per moment of
    the exchange, in its time order."""
    missing = {"time", "bid", "ask"} - set(df.columns)
    if missing:
        raise ValueError(f"quotes need the columns time, bid and ask; missing {', '.join(sorted(missing))}")
    columns = [pl.col("time").cast(pl.Int64),
               (pl.col("recv_time") if "recv_time" in df.columns else pl.lit(None)).cast(pl.Int64).alias("recv_time")]
    columns += [(pl.col(c) if c in df.columns else pl.lit(None)).cast(pl.Float64).alias(c) for c in _QUOTE_COLUMNS]
    return df.select(columns).sort("time").unique("time", keep="last", maintain_order=True)


def quotes_from_trades(trades: pl.DataFrame) -> pl.DataFrame:
    """Quotes as trades show them, for markets whose quotes were not recorded: a trade
    whose buyer was the maker filled at the bid, any other at the ask. Each side is the
    price of its last trade, so a quote that changed without a trade is not seen, and the
    sizes are unknown (NaN)."""
    at_bid = pl.col("buyer_maker").cast(pl.Utf8).str.to_lowercase() == "true"
    return trades.sort("time").select(
        pl.col("time").cast(pl.Int64),
        pl.when(at_bid).then(pl.col("price")).cast(pl.Float64).alias("bid"),
        pl.when(~at_bid).then(pl.col("price")).cast(pl.Float64).alias("ask"),
    ).with_columns(pl.col(["bid", "ask"]).forward_fill()).drop_nulls().unique(
        "time", keep="last", maintain_order=True)


def _arrays(frame: pl.DataFrame) -> dict[str, np.ndarray]:
    """A market's quotes as plain arrays: the simulation needs nothing more, and arrays
    keep a worker's memory to the data itself."""
    out = {"time": frame["time"].to_numpy(),
           "recv_time": frame["recv_time"].cast(pl.Float64).to_numpy()}
    out.update({c: frame[c].to_numpy().astype(np.float64) for c in _QUOTE_COLUMNS})
    return out


def _align(markets: dict[str, dict[str, np.ndarray]], clock: str) -> tuple[np.ndarray, dict[str, dict[str, np.ndarray]]]:
    """Every market's quotes in force, on the decision clock, at each moment any of them
    changed, from the first moment all of them are known; `age` is how long ago each one
    last changed."""
    ordered = {}
    for role, q in markets.items():
        if clock == "recv":
            known = ~np.isnan(q["recv_time"])
            if not known.any():
                raise ValueError("These quotes have no time of receipt: decide on the exchange's clock")
            at = q["recv_time"][known].astype(np.int64)
            rows = np.flatnonzero(known)[np.argsort(at, kind="stable")]
            at = np.sort(at, kind="stable")
        else:
            at, rows = q["time"], np.arange(len(q["time"]))
        ordered[role] = (at, rows)
    times = np.unique(np.concatenate([at for at, _ in ordered.values()]))
    positions = {role: np.searchsorted(at, times, side="right") - 1 for role, (at, _) in ordered.items()}
    keep = np.logical_and.reduce([pos >= 0 for pos in positions.values()])
    times = times[keep]
    columns = {}
    for role, (at, rows) in ordered.items():
        pos = positions[role][keep]
        source = rows[pos]
        columns[role] = {"time": times, "age": times - at[pos],
                         **{c: markets[role][c][source] for c in _QUOTE_COLUMNS}}
    return times, columns


class _Book:
    """Quotes of one market on the exchange's clock, looked up at any time."""

    def __init__(self, q: dict[str, np.ndarray]) -> None:
        self.time = q["time"]
        self.columns = {c: q[c] for c in _QUOTE_COLUMNS}

    def at(self, t: int) -> dict[str, float] | None:
        i = int(np.searchsorted(self.time, t, side="right")) - 1
        if i < 0:
            return None
        return {c: float(v[i]) for c, v in self.columns.items()}

    def mid(self, t: int) -> float:
        q = self.at(t)
        return (q["bid"] + q["ask"]) / 2 if q else np.nan


def _value(asset: str, value_in: str, markets: dict[str, Market], mid: Callable[[str], float]) -> float | None:
    """One unit of `asset` in `value_in`, along the markets, at their mid prices."""
    if asset == value_in:
        return 1.0
    seen, queue = {asset}, deque([(asset, 1.0)])
    while queue:
        current, rate = queue.popleft()
        for key, m in markets.items():
            if current not in (m.base, m.quote):
                continue
            nxt = m.quote if m.base == current else m.base
            if nxt in seen:
                continue
            price = mid(key)
            if not price or not np.isfinite(price):
                continue
            step = rate * price if m.base == current else rate / price
            if nxt == value_in:
                return step
            seen.add(nxt)
            queue.append((nxt, step))
    return None


def _plan(legs: list[dict[str, Any]], markets: dict[str, Market], quotes: dict[str, dict[str, float]]) -> list[dict[str, Any]]:
    """Each leg's amount and limit price at the quotes the strategy saw; a leg without an
    amount trades what the one before it is expected to give."""
    planned, carry = [], None
    for k, leg in enumerate(legs):
        m, q = markets[leg["key"]], quotes[leg["key"]]
        limit = q["ask"] if leg["side"] == "buy" else q["bid"]
        if leg["side"] == "buy":
            spend = leg["spend"] if leg["spend"] is not None else carry[1] if carry and carry[0] == m.quote else None
            if spend is None:
                raise ValueError(f"Leg {k + 1} buys with {m.quote}, which the leg before it does not give: give it spend=")
            qty = spend / limit
            carry = (m.base, qty * (1 - m.fee_pct / 100))
        else:
            qty = leg["qty"] if leg["qty"] is not None else carry[1] if carry and carry[0] == m.base else None
            if qty is None:
                raise ValueError(f"Leg {k + 1} sells {m.base}, which the leg before it does not give: give it qty=")
            carry = (m.quote, qty * limit * (1 - m.fee_pct / 100))
        planned.append({**leg, "qty": qty, "limit": limit})
    return planned


def _fill(leg: dict[str, Any], m: Market, q: dict[str, float] | None, rules: OrderRules,
          balances: dict[str, float] | None) -> dict[str, Any]:
    """How much of a leg fills against the quotes it meets, and what it moves."""
    out = {"key": leg["key"], "side": leg["side"], "wanted": leg["qty"], "limit": leg["limit"], "filled": 0.0,
           "price": None, "status": "missed", "moves": {}}
    if q is None:
        return {**out, "reason": "no quotes yet"}
    buy = leg["side"] == "buy"
    price = q["ask"] if buy else q["bid"]
    if not np.isfinite(price):
        return {**out, "reason": "no price"}
    if rules.order_type == "ioc_limit" and (price > leg["limit"] if buy else price < leg["limit"]):
        return {**out, "price": price, "reason": "price moved"}
    qty, reason = leg["qty"], ""
    size = q["ask_qty"] if buy else q["bid_qty"]
    if np.isfinite(size) and size < qty:
        qty, reason = size, "size"
    if balances is not None:
        have = balances.get(m.quote if buy else m.base, 0.0)
        can = have / price if buy else have
        if can < qty:
            qty, reason = max(can, 0.0), "balance"
    if qty <= 0:
        return {**out, "price": price, "reason": reason or "nothing to fill"}
    fee = m.fee_pct / 100
    moves = ({m.base: qty * (1 - fee), m.quote: -qty * price} if buy
             else {m.base: -qty, m.quote: qty * price * (1 - fee)})
    status = "filled" if qty >= leg["qty"] * (1 - 1e-9) else "partial"
    return {**out, "filled": qty, "price": price, "status": status, "moves": moves, "reason": reason}


def _unwind(moved: dict[str, float], markets: dict[str, Market], books: dict[str, _Book], t: int,
            value_in: str) -> list[dict[str, Any]]:
    """Market orders turning what a broken cycle left behind back into `value_in`, at the
    quotes in force at `t`: a holding sold at the bid, a shortfall bought back at the ask,
    on a market between the asset and `value_in`. An asset without such a market stays."""
    out = []
    for asset, amount in list(moved.items()):
        if asset == value_in or abs(amount) < 1e-12:
            continue
        for key, m in markets.items():
            if {m.base, m.quote} != {asset, value_in}:
                continue
            q = books[key].at(t)
            if q is None:
                break
            fee = m.fee_pct / 100
            if m.base == asset:
                side, qty = ("sell", amount) if amount > 0 else ("buy", -amount / (1 - fee))
                price = q["bid"] if side == "sell" else q["ask"]
                moves = ({asset: -qty, value_in: qty * price * (1 - fee)} if side == "sell"
                         else {asset: qty * (1 - fee), value_in: -qty * price})
                fee_value = qty * price * fee
            else:
                side = "buy" if amount > 0 else "sell"
                price = q["ask"] if side == "buy" else q["bid"]
                qty = amount / price if side == "buy" else -amount / (1 - fee) / price
                moves = ({asset: -qty * price, value_in: qty * (1 - fee)} if side == "buy"
                         else {asset: qty * price * (1 - fee), value_in: -qty})
                fee_value = qty * fee
            out.append({"key": key, "side": side, "qty": qty, "price": price, "moves": moves, "fee": fee_value})
            break
    return out


Binding = dict[str, "str | list[str]"]


def _keys(binding: Binding) -> list[str]:
    return list(dict.fromkeys(k for v in binding.values() for k in (v if isinstance(v, list) else [v])))


def bindings(code: str, markets: dict[str, Market], rules: OrderRules,
             params: dict[str, Any] | None = None) -> list[Binding]:
    """Which markets fill the strategy's market arguments on each run: each group its
    function returning Groups chooses, in order; without one, the argument of the same
    name, or for a list of markets, all of them."""
    roles = market_inputs(code)
    many = list_input(code)
    if not roles:
        raise ValueError("The strategy reads no market: give it an argument typed Quotes")
    if not picker_name(code):
        if many:
            return [{many: list(markets)}]
        missing = [r for r in roles if r not in markets]
        if missing:
            raise ValueError(f"Choose the market of {', '.join(missing)}")
        return [{role: role for role in roles}]
    infos = [MarketInfo(key, m.symbol, m.base, m.quote, m.fee_pct, m.exchange) for key, m in markets.items()]
    groups = call_pick(code, infos, params or {})
    if not groups:
        raise ValueError("The strategy chose no group of these markets")
    if len(groups) > rules.max_groups:
        raise ValueError(f"The strategy chose {len(groups)} groups, more than {rules.max_groups}: choose fewer markets")
    out = []
    for group in groups:
        if many:
            out.append({many: group})
        elif len(group) != len(roles):
            raise ValueError(f"A group of {len(group)} markets ({', '.join(markets[k].symbol for k in group)}) "
                             f"for a strategy reading {len(roles)}: {', '.join(roles)}")
        else:
            out.append(dict(zip(roles, group)))
    return out


def _routes(code: str, binding: Binding, frames: dict[str, dict[str, np.ndarray]], markets: dict[str, Market],
            rules: OrderRules, params: dict[str, Any] | None,
            window: tuple[int, int] | None = None) -> list[dict[str, Any]]:
    """The routes of one run of the strategy, each market input bound to a market key, or
    a list of them, with only the moments they want to trade: time on the decision clock,
    score and the quotes seen."""
    times, aligned = _align({key: frames[key] for key in _keys(binding)}, rules.clock)
    if not len(times):
        return []
    quotes = {key: Quotes(cols, markets[key].symbol, markets[key].base, markets[key].quote) for key, cols in aligned.items()}
    inputs = {role: [quotes[k] for k in v] if isinstance(v, list) else quotes[v] for role, v in binding.items()}
    key_of = {id(q): key for key, q in quotes.items()}
    out = []
    for orders in call_orders(code, inputs, params or {}):
        legs = []
        for leg in orders.legs:
            if id(leg.market) not in key_of:
                raise ValueError("A leg trades a market the strategy does not read")
            legs.append({"key": key_of[id(leg.market)], "side": leg.side, "spend": leg.spend, "qty": leg.qty})
        when = np.broadcast_to(np.asarray(orders.when, dtype=bool), (len(times),))
        wants = when if window is None else when & (times >= window[0]) & (times < window[1])
        idx = np.flatnonzero(wants)
        score = orders.score if orders.score is not None else np.zeros(len(times))
        score = np.broadcast_to(np.asarray(score, dtype=np.float64), (len(times),))
        windows, run_of = _windows(when, times, score, window, idx)
        keys = {leg["key"] for leg in legs}
        out.append({
            "label": ", ".join(f"{leg['side']} {markets[leg['key']].symbol}" for leg in legs),
            "legs": legs, "times": times[idx], "scores": score[idx].astype(np.float64),
            "seen": {k: {c: aligned[k][c][idx] for c in _QUOTE_COLUMNS} for k in keys},
            "first_time": int(times[0]), "last_time": int(times[-1]),
            "moments": len(times) if window is None else int(((times >= window[0]) & (times < window[1])).sum()),
            "windows": windows, "run_of": run_of,
        })
    return out


def _windows(when: np.ndarray, times: np.ndarray, score: np.ndarray, window: tuple[int, int] | None,
             idx: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """The runs of `when` opening inside `window`: when each opened and closed, whether it
    was still open at the last moment, its best score; and for each moment of `idx`, the
    run it is in, or -1 for a run opened before the window."""
    edges = np.diff(np.concatenate(([0], when.view(np.int8), [0])))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    if window is not None:
        keep = (times[starts] >= window[0]) & (times[starts] < window[1]) if len(starts) else np.zeros(0, bool)
        starts, ends = starts[keep], ends[keep]
    still_open = ends >= len(times)
    closes = times[np.minimum(ends, len(times) - 1)]
    if len(starts):
        padded = np.append(np.nan_to_num(score, nan=-np.inf), -np.inf)
        best = np.maximum.reduceat(padded, np.column_stack((starts, ends)).ravel())[::2]
    else:
        best = np.zeros(0, dtype=np.float64)
    best[np.isneginf(best)] = np.nan
    run = np.searchsorted(starts, idx, side="right") - 1
    safe = np.maximum(run, 0)
    run_of = np.where((run >= 0) & (idx < (ends[safe] if len(ends) else safe)), run, -1)
    windows = {"open": times[starts], "close": closes, "still_open": still_open, "best": best,
               "status": np.zeros(len(starts), dtype=np.int8), "cycle": [None] * len(starts)}
    return windows, run_of


class _Account:
    """An account trading routes, cycle by cycle, kept across chunks of time: what is in
    flight, the prices each route last traded, the balances and every total."""

    def __init__(self, markets: dict[str, Market], rules: OrderRules, windows: bool = True) -> None:
        self.markets, self.rules = markets, rules
        self.keep_windows = windows
        self.windows: list[dict[str, Any]] = []
        self.latency = round(rules.latency_ms / 1000 * rules.time_per_second)
        self.balances = dict(rules.balances) if rules.balances is not None else None
        self.start_balances = dict(self.balances) if self.balances is not None else None
        self.per_route: dict[str, dict[str, Any]] = {}
        self.busy: dict[str, int] = {}
        self.busy_all: int | None = None
        self.last_moment: int | None = None
        self.last_prices: dict[str, tuple] = {}
        self.totals = {"pnl": 0.0, "expected": 0.0, "fees": 0.0, "unwinds": 0, "notional": 0.0}
        self.counts = {"filled": 0, "partial": 0, "missed": 0}
        self.cycles: list[dict[str, Any]] = []
        self.curve: list[tuple[int, float]] = []
        self.moments = 0
        self.span: list[int] = []

    def _route_stats(self, label: str, legs: list[dict[str, Any]]) -> dict[str, Any]:
        return self.per_route.setdefault(label, {
            "label": label, "signals": 0, "cycles": 0, "filled": 0, "partial": 0, "missed": 0, "pnl": 0.0,
            "expected": 0.0, "route": len(self.per_route),
            "markets": [self.markets[leg["key"]].symbol for leg in legs], "sides": [leg["side"] for leg in legs]})

    def replay(self, cycles: list[dict[str, Any]], books: dict[str, _Book]) -> None:
        """Cycles a bot sent, each traded as it was: `legs` of key, side, qty and limit,
        sent at `time`."""
        for c in cycles:
            label = ", ".join(f"{leg['side']} {self.markets[leg['key']].symbol}" for leg in c["legs"])
            self._route_stats(label, c["legs"])["signals"] += 1
            self.span += [c["time"], c["time"]]
            self.moments += 1
            seen = {leg["key"]: books[leg["key"]].at(c["time"]) for leg in c["legs"] if leg["key"] in books}
            seen = {k: q for k, q in seen.items() if q}
            self._cycle({"label": label}, c["legs"], seen, int(c["time"]), 0.0, books)

    def trade(self, routes: list[dict[str, Any]], books: dict[str, _Book]) -> None:
        rules, markets = self.rules, self.markets
        for r in routes:
            stats = self._route_stats(r["label"], r["legs"])
            stats["signals"] += len(r["times"])
            self.span += [r["first_time"], r["last_time"]]
        self.moments += max((r["moments"] for r in routes), default=0)
        if not routes:
            return
        times = np.concatenate([r["times"] for r in routes])
        scores = np.concatenate([r["scores"] for r in routes])
        which = np.concatenate([np.full(len(r["times"]), i) for i, r in enumerate(routes)])
        index = np.concatenate([np.arange(len(r["times"])) for r in routes])
        for e in np.lexsort((-scores, times)):
            ri, k, t = int(which[e]), int(index[e]), int(times[e])
            route = routes[ri]
            label = route["label"]
            held = self.busy_all if rules.concurrency == "one" else self.busy.get(label)
            if held is not None and t < held:
                continue
            if rules.concurrency == "one" and t == self.last_moment:
                continue
            seen = {key: {c: float(v[k]) for c, v in cols.items()} for key, cols in route["seen"].items()}
            planned = _plan(route["legs"], markets, seen)
            prices = tuple(leg["limit"] for leg in planned)
            if prices == self.last_prices.get(label):
                continue
            self.last_prices[label] = prices
            status, record = self._cycle(route, planned, seen, t, float(scores[e]), books)
            run = int(route["run_of"][k])
            if self.keep_windows and run >= 0:
                windows, code = route["windows"], WINDOW_STATUSES.index(status)
                if windows["cycle"][run] is None or code > windows["status"][run]:
                    windows["status"][run], windows["cycle"][run] = code, record
        if self.keep_windows:
            for r in routes:
                if len(r["windows"]["open"]):
                    self.windows.append({**r["windows"], "route": self.per_route[r["label"]]["route"]})

    def _cycle(self, route, planned, seen, t, score, books) -> None:
        rules, markets, balances = self.rules, self.markets, self.balances
        at = t + self.latency
        fills = []
        for leg in planned:
            fill = _fill(leg, markets[leg["key"]], books[leg["key"]].at(at), rules, balances)
            if balances is not None:
                for asset, amount in fill["moves"].items():
                    balances[asset] = balances.get(asset, 0.0) + amount
            fills.append(fill)
        done = at
        moved: dict[str, float] = {}
        for fill in fills:
            for asset, amount in fill["moves"].items():
                moved[asset] = moved.get(asset, 0.0) + amount
        status = ("filled" if all(f["status"] == "filled" for f in fills)
                  else "missed" if all(f["status"] == "missed" for f in fills) else "partial")
        unwinds = []
        if rules.unwind and status == "partial":
            unwinds = _unwind(moved, markets, books, at + self.latency, rules.value_in)
            for u in unwinds:
                for asset, amount in u["moves"].items():
                    moved[asset] = moved.get(asset, 0.0) + amount
                    if balances is not None:
                        balances[asset] = balances.get(asset, 0.0) + amount
            if unwinds:
                done = at + self.latency
        if rules.concurrency == "one":
            self.busy_all, self.last_moment = done, t
        else:
            self.busy[route["label"]] = done

        def mid_met(key: str) -> float:
            return books[key].mid(at) if key in books else np.nan

        def mid_seen(key: str) -> float:
            q = seen.get(key)
            return (q["bid"] + q["ask"]) / 2 if q else mid_met(key)

        pnl = sum(amount * (_value(asset, rules.value_in, markets, mid_met) or 0.0) for asset, amount in moved.items())
        expected = _expected(planned, markets, mid_seen, rules.value_in)
        fees = sum(_fee_value(f, markets, mid_met, rules.value_in) for f in fills) + sum(u["fee"] for u in unwinds)
        notional = _notional(planned[0], markets, mid_seen, rules.value_in)
        self.counts[status] += 1
        stats = self.per_route[route["label"]]
        stats["cycles"] += 1
        stats[status] += 1
        stats["pnl"] += pnl
        stats["expected"] += expected
        totals = self.totals
        totals["pnl"] += pnl
        totals["expected"] += expected
        totals["fees"] += fees
        totals["unwinds"] += len(unwinds)
        totals["notional"] += notional or 0.0
        self.curve.append((at, totals["pnl"]))
        record = None
        if self.keep_windows or len(self.cycles) < rules.cycles_reported:
            record = {
                "route": route["label"], "time": t, "filled_at": at, "status": status, "score": score,
                "expected": expected, "pnl": pnl,
                "legs": [{"market": markets[f["key"]].symbol} | {k: f[k] for k in ("side", "wanted", "filled", "limit", "price", "status")}
                         | ({"reason": f["reason"]} if f.get("reason") else {}) for f in fills],
                **({"unwind": [{"market": markets[u["key"]].symbol, "side": u["side"], "qty": u["qty"], "price": u["price"]}
                               for u in unwinds]} if unwinds else {}),
            }
            if len(self.cycles) < rules.cycles_reported:
                self.cycles.append(record)
        return status, record

    def report(self) -> dict[str, Any]:
        rules, totals, counts = self.rules, self.totals, self.counts
        attempted = sum(counts.values())
        stats = {
            "moments": self.moments, "routes": len(self.per_route),
            "signals": sum(r["signals"] for r in self.per_route.values()), "cycles": attempted, **counts,
            "pnl": totals["pnl"], "expected_pnl": totals["expected"], "fees": totals["fees"],
            "lost_to_latency_and_size": totals["expected"] - totals["pnl"], "unwinds": totals["unwinds"],
            "fill_rate": counts["filled"] / attempted if attempted else None,
            "avg_pnl_bps": totals["pnl"] / totals["notional"] * 1e4 if totals["notional"] else None,
            "start": min(self.span) if self.span else None, "end": max(self.span) if self.span else None,
            "value_in": rules.value_in, "latency_ms": rules.latency_ms, "order_type": rules.order_type,
            "concurrency": rules.concurrency, "clock": rules.clock,
        }
        windows = self._window_report() if self.keep_windows else None
        if windows:
            stats["windows"] = windows["summary"]
        return {
            "stats": stats, "cycles": self.cycles, "cycles_total": attempted,
            "routes": sorted(({k: v for k, v in r.items() if k != "route"} for r in self.per_route.values()),
                             key=lambda r: r["pnl"], reverse=True),
            "curve": _thin(self.curve, rules.curve_points),
            "balances": {"start": self.start_balances, "end": self.balances},
            **({"windows": windows} if windows else {}),
        }

    def _window_report(self) -> dict[str, Any] | None:
        rules = self.rules
        if not self.windows:
            return None
        cat = {k: np.concatenate([w[k] for w in self.windows]) for k in ("open", "close", "still_open", "best", "status")}
        cycles = [c for w in self.windows for c in w["cycle"]]
        route = np.concatenate([np.full(len(w["open"]), w["route"]) for w in self.windows])
        ms = (cat["close"] - cat["open"]) / rules.time_per_second * 1000
        status = cat["status"]
        labels = {r["route"]: r["label"] for r in self.per_route.values()}
        for r in self.per_route.values():
            mine = route == r["route"]
            n = int(mine.sum())
            r.update({"windows": n, "caught": int((status[mine] == WINDOW_STATUSES.index("filled")).sum()),
                      "open_ms_p50": float(np.median(ms[mine])) if n else None,
                      "open_ms_p90": float(np.quantile(ms[mine], 0.9)) if n else None,
                      "longer_than_latency": float((ms[mine] > rules.latency_ms).mean()) if n else None})
        positive = ms[ms > 0]
        curve = []
        if len(positive):
            lo, hi = positive.min(), positive.max()
            points = np.unique(np.geomspace(lo, hi, rules.lifetime_points)) if hi > lo else np.array([lo])
            curve = [[float(p), float((ms >= p).mean())] for p in points]
        order = np.argsort(-np.nan_to_num(cat["best"], nan=-np.inf), kind="stable")[: rules.windows_reported]
        order = order[np.argsort(cat["open"][order], kind="stable")]
        best = [None if np.isnan(v) else float(v) for v in cat["best"][order]]
        listed = {"open": cat["open"][order].tolist(), "open_ms": ms[order].tolist(), "best": best,
                  "status": [WINDOW_STATUSES[int(v)] for v in status[order]], "route": route[order].tolist(),
                  "still_open": cat["still_open"][order].tolist(), "cycle": [cycles[i] for i in order]}
        routes = [{"label": labels[i], **{k: r[k] for k in ("markets", "sides")}}
                  for i, r in sorted((r["route"], r) for r in self.per_route.values())]
        summary = {
            "count": len(ms),
            "open_ms_p10": float(np.quantile(ms, 0.1)), "open_ms_p50": float(np.median(ms)),
            "open_ms_p90": float(np.quantile(ms, 0.9)),
            "longer_than_latency": float((ms > rules.latency_ms).mean()),
            **{name: int((status == code).sum()) for code, name in enumerate(WINDOW_STATUSES)},
        }
        return {"summary": summary, "lifetime_curve": curve, "list": listed, "routes": routes,
                "listed": len(order), "total": len(ms)}


def _sweep_accounts(markets: dict[str, Market], rules: OrderRules) -> list[_Account]:
    return [_Account(markets, replace(rules, latency_ms=ms, latency_sweep_ms=(), cycles_reported=0), windows=False)
            for ms in rules.latency_sweep_ms if ms != rules.latency_ms]


def _sweep_report(account: _Account, others: list[_Account]) -> list[dict[str, Any]]:
    if not others:
        return []
    rows = []
    for a in [account, *others]:
        c, n = a.counts, sum(a.counts.values())
        rows.append({"latency_ms": a.rules.latency_ms, "pnl": a.totals["pnl"], "expected": a.totals["expected"],
                     "cycles": n, **c, "fill_rate": c["filled"] / n if n else None})
    return sorted(rows, key=lambda r: r["latency_ms"])


def _simulate(routes: list[dict[str, Any]], frames: dict[str, dict[str, np.ndarray]], markets: dict[str, Market],
              rules: OrderRules) -> dict[str, Any]:
    account, others = _Account(markets, rules), _sweep_accounts(markets, rules)
    books = {key: _Book(f) for key, f in frames.items()}
    for a in others:
        a.trade(routes, books)
    account.trade(routes, books)
    return {**account.report(), "sweep": _sweep_report(account, others)}


def simulate_orders(code: str, frames: dict[str, pl.DataFrame], markets: dict[str, Market],
                    rules: OrderRules | None = None, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Trade a strategy over several markets. `frames` maps each market to its quotes (see
    quotes_frame), `markets` to what it trades: by the strategy's market arguments, or any
    keys when the strategy chooses its groups of markets itself."""
    rules = rules or OrderRules()
    if set(frames) != set(markets):
        raise ValueError("Every market needs both its quotes and what it trades")
    runs = bindings(code, markets, rules, params)
    used = {k for b in runs for k in _keys(b)}
    arrays = {key: _arrays(quotes_frame(f)) for key, f in frames.items() if key in used}
    routes = []
    for binding in runs:
        routes += _routes(code, binding, arrays, markets, rules, params)
    result = _simulate(routes, arrays, markets, rules)
    result["stats"]["groups"] = len(runs)
    return result


def simulate_chunked(code: str, markets: dict[str, Market], read: Callable[[str, int, int], pl.DataFrame],
                     start: int, end: int, rules: OrderRules | None = None,
                     params: dict[str, Any] | None = None) -> dict[str, Any]:
    """simulate_orders over any length of time: quotes are read a chunk at a time with
    `read(key, from, to)`, which gives a market's quotes in [from, to) and the last one
    before. Only a chunk of every market is in memory at once. A route deciding at a
    chunk's start sees `warmup_s` of quotes before it."""
    rules = rules or OrderRules()
    runs = bindings(code, markets, rules, params)
    keys = sorted({k for b in runs for k in _keys(b)})
    per_second = rules.time_per_second
    chunk = max(1, round(rules.chunk_s * per_second))
    warmup = round(rules.warmup_s * per_second)
    tail = 2 * round(max((rules.latency_ms, *rules.latency_sweep_ms)) / 1000 * per_second) + round(per_second)
    account, others = _Account(markets, rules), _sweep_accounts(markets, rules)
    for t0 in range(int(start), int(end), chunk):
        t1 = min(t0 + chunk, int(end))
        frames = {key: _arrays(quotes_frame(read(key, t0 - warmup, t1 + tail))) for key in keys}
        frames = {key: f for key, f in frames.items() if len(f["time"])}
        routes = []
        for binding in runs:
            if all(k in frames for k in _keys(binding)):
                routes += _routes(code, binding, frames, markets, rules, params, window=(t0, t1))
        books = {key: _Book(f) for key, f in frames.items()}
        for a in others:
            a.trade(routes, books)
        account.trade(routes, books)
    result = {**account.report(), "sweep": _sweep_report(account, others)}
    result["stats"]["groups"] = len(runs)
    return result


def replay_chunked(cycles: pl.DataFrame, markets: dict[str, Market], read: Callable[[str, int, int], pl.DataFrame],
                   start: int, end: int, rules: OrderRules | None = None) -> dict[str, Any]:
    """A bot's own cycles traded on the quotes, read a chunk at a time as simulate_chunked
    does. `cycles` has a row per leg: cycle_id, time (when it was sent), leg, key, side,
    price, qty."""
    rules = rules or OrderRules()
    unknown = sorted(set(cycles["key"].unique().to_list()) - set(markets))
    if unknown:
        raise ValueError(f"No quotes for {', '.join(unknown)}")
    legs = cycles.sort("time", "cycle_id", "leg")
    per_second = rules.time_per_second
    chunk = max(1, round(rules.chunk_s * per_second))
    tail = 2 * round(max((rules.latency_ms, *rules.latency_sweep_ms)) / 1000 * per_second) + round(per_second)
    account, others = _Account(markets, rules), _sweep_accounts(markets, rules)
    for t0 in range(int(start), int(end), chunk):
        t1 = min(t0 + chunk, int(end))
        part = legs.filter((pl.col("time") >= t0) & (pl.col("time") < t1))
        if not part.height:
            continue
        keys = sorted(set(part["key"].to_list()))
        frames = {key: _arrays(quotes_frame(read(key, t0, t1 + tail))) for key in keys}
        books = {key: _Book(f) for key, f in frames.items() if len(f["time"])}
        sent = []
        for (_, time), group in part.group_by(["cycle_id", "time"], maintain_order=True):
            sent.append({"time": int(time), "legs": [
                {"key": key, "side": side, "qty": float(qty), "limit": float(price)}
                for key, side, qty, price in group.sort("leg").select("key", "side", "qty", "price").iter_rows()]})
        sent.sort(key=lambda c: c["time"])
        for a in others:
            a.replay(sent, books)
        account.replay(sent, books)
    return {**account.report(), "sweep": _sweep_report(account, others)}


def replay_chunked_task(cycles: bytes, markets: dict[str, dict[str, Any]], start: int, end: int,
                        rules: dict[str, Any] | None = None, host: Any = None) -> dict[str, Any]:
    """replay_chunked for a worker, via executor.call(): the cycles as Arrow IPC stream
    bytes, the quotes asked of the host as simulate_chunked_task does."""
    import io

    def read(key: str, a: int, b: int) -> pl.DataFrame:
        return pl.read_ipc_stream(io.BytesIO(host.request("quotes", key=key, start=a, end=b)))

    return replay_chunked(pl.read_ipc_stream(io.BytesIO(cycles)), {k: Market(**m) for k, m in markets.items()},
                          read, start, end, OrderRules.from_dict(rules or {}))


def simulate_chunked_task(code: str, markets: dict[str, dict[str, Any]], start: int, end: int,
                          rules: dict[str, Any] | None = None, params: dict[str, Any] | None = None,
                          host: Any = None) -> dict[str, Any]:
    """simulate_chunked for a worker, via executor.call(): the quotes come from the host,
    asked for with host.request("quotes", key=, start=, end=) as Arrow IPC stream bytes."""
    import io

    def read(key: str, a: int, b: int) -> pl.DataFrame:
        return pl.read_ipc_stream(io.BytesIO(host.request("quotes", key=key, start=a, end=b)))

    return simulate_chunked(code, {k: Market(**m) for k, m in markets.items()}, read, start, end,
                            OrderRules.from_dict(rules or {}), params)


def _ipc_frames(frames: dict[str, bytes]) -> dict[str, pl.DataFrame]:
    import io
    return {key: pl.read_ipc_stream(io.BytesIO(data)) for key, data in frames.items()}


def simulate_orders_task(code: str, frames: dict[str, bytes], markets: dict[str, dict[str, Any]],
                         rules: dict[str, Any] | None = None, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """simulate_orders for a worker, via executor.call(): each market's quotes as Arrow IPC
    stream bytes, what each trades and the rules as plain dicts."""
    return simulate_orders(code, _ipc_frames(frames), {k: Market(**m) for k, m in markets.items()},
                           OrderRules.from_dict(rules or {}), params)


def groups_task(code: str, markets: dict[str, dict[str, Any]], params: dict[str, Any] | None = None,
                rules: dict[str, Any] | None = None) -> dict[str, Any]:
    """Which markets the strategy trades together, for a worker: the groups as keys and
    the markets none of them uses."""
    runs = bindings(code, {k: Market(**m) for k, m in markets.items()}, OrderRules.from_dict(rules or {}), params)
    used = {k for b in runs for k in _keys(b)}
    return {"groups": [_keys(b) for b in runs], "unused": [k for k in markets if k not in used]}


def _expected(planned: list[dict[str, Any]], markets: dict[str, Market], mid: Callable[[str], float], value_in: str) -> float:
    moved: dict[str, float] = {}
    for leg in planned:
        m, fee = markets[leg["key"]], markets[leg["key"]].fee_pct / 100
        if leg["side"] == "buy":
            pairs = {m.base: leg["qty"] * (1 - fee), m.quote: -leg["qty"] * leg["limit"]}
        else:
            pairs = {m.base: -leg["qty"], m.quote: leg["qty"] * leg["limit"] * (1 - fee)}
        for asset, amount in pairs.items():
            moved[asset] = moved.get(asset, 0.0) + amount
    return sum(amount * (_value(asset, value_in, markets, mid) or 0.0) for asset, amount in moved.items())


def _fee_value(fill: dict[str, Any], markets: dict[str, Market], mid: Callable[[str], float], value_in: str) -> float:
    if not fill["filled"]:
        return 0.0
    m = markets[fill["key"]]
    fee = m.fee_pct / 100
    if fill["side"] == "buy":
        return fill["filled"] * fee * (_value(m.base, value_in, markets, mid) or 0.0)
    return fill["filled"] * fill["price"] * fee * (_value(m.quote, value_in, markets, mid) or 0.0)


def _notional(leg: dict[str, Any], markets: dict[str, Market], mid: Callable[[str], float], value_in: str) -> float | None:
    """What the first leg puts in, in `value_in`: what per-cycle bps are of."""
    m = markets[leg["key"]]
    if leg["side"] == "buy":
        rate = _value(m.quote, value_in, markets, mid)
        return leg["qty"] * leg["limit"] * rate if rate else None
    rate = _value(m.base, value_in, markets, mid)
    return leg["qty"] * rate if rate else None


def _thin(points: list[tuple[int, float]], limit: int) -> list[list[float]]:
    if len(points) <= limit:
        return [[t, v] for t, v in points]
    step = len(points) / limit
    picked = [points[int(k * step)] for k in range(limit)]
    picked[-1] = points[-1]
    return [[t, v] for t, v in picked]


__all__ = [
    "CLOCKS", "CONCURRENCY", "Market", "ORDER_TYPES", "OrderRules", "WINDOW_STATUSES", "bindings", "groups_task", "quotes_frame",
    "replay_chunked", "replay_chunked_task",
    "quotes_from_trades", "simulate_chunked", "simulate_chunked_task",
    "simulate_orders", "simulate_orders_task",
]
