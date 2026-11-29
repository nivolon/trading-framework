"""A strategy over several markets, traded with latency, sizes, fees and balances."""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from tradingkit.backtest import Market, OrderRules, quotes_from_trades, simulate_orders
from tradingkit.backtest.orders import _windows
from tradingkit.core.script_ast import script_params
from tradingkit.core.script_errors import ScriptError
from tradingkit.script_api import describe, market_inputs

MS = 1000  # quotes are in microseconds

TRIANGLE = '''
def triangle(btcusdt: Quotes, bnbbtc: Quotes, bnbusdt: Quotes, min_bps: float = 10, size: float = 1000) -> Orders:
    edge = bnbusdt.bid / (btcusdt.ask * bnbbtc.ask) - 1
    return Orders(when=edge * 1e4 > min_bps, legs=[buy(btcusdt, spend=size), buy(bnbbtc), sell(bnbusdt)])
'''

MARKETS = {
    "btcusdt": Market("BTCUSDT", "BTC", "USDT", fee_pct=0.0),
    "bnbbtc": Market("BNBBTC", "BNB", "BTC", fee_pct=0.0),
    "bnbusdt": Market("BNBUSDT", "BNB", "USDT", fee_pct=0.0),
}


def _flat(price: float, times=(0,)) -> pl.DataFrame:
    return pl.DataFrame({"time": list(times), "bid": [price] * len(times), "ask": [price] * len(times)})


def _frames(window_ms: int = 50, bid_qty: float | None = None) -> dict[str, pl.DataFrame]:
    """BTC at 100 USDT, BNB at 0.1 BTC and 10 USDT, except for `window_ms` from 1 s on,
    when BNB/USDT is bid at 10.05: 50 bps around the triangle."""
    bnbusdt = pl.DataFrame({
        "time": [0, 1000 * MS, (1000 + window_ms) * MS, 5000 * MS],
        "bid": [10.0, 10.05, 10.0, 10.0], "ask": [10.0, 10.05, 10.0, 10.0],
        "bid_qty": [None, bid_qty, None, None],
    }, schema_overrides={"bid_qty": pl.Float64})
    return {"btcusdt": _flat(100.0, (0, 5000 * MS)), "bnbbtc": _flat(0.1, (0, 5000 * MS)), "bnbusdt": bnbusdt}


def _run(rules: OrderRules | None = None, frames=None, markets=MARKETS, params=None):
    return simulate_orders(TRIANGLE, frames or _frames(), markets, rules or OrderRules(), params)


def test_a_window_caught_in_time_pays_what_it_shows():
    result = _run()
    s = result["stats"]
    assert s["cycles"] == 1 and s["filled"] == 1
    assert s["pnl"] == pytest.approx(5.0)
    assert s["expected_pnl"] == pytest.approx(5.0)
    assert s["avg_pnl_bps"] == pytest.approx(50.0)
    assert [leg["status"] for leg in result["cycles"][0]["legs"]] == ["filled"] * 3


def test_a_window_shorter_than_the_latency_is_missed_by_a_limit_order():
    result = _run(OrderRules(latency_ms=100))
    s = result["stats"]
    assert s["partial"] == 1 and s["filled"] == 0
    last = result["cycles"][0]["legs"][2]
    assert last["status"] == "missed" and last["reason"] == "price moved"
    assert s["lost_to_latency_and_size"] == pytest.approx(5.0)


def test_a_market_order_fills_late_at_the_price_it_meets():
    s = _run(OrderRules(latency_ms=100, order_type="market"))["stats"]
    assert s["filled"] == 1 and s["pnl"] == pytest.approx(0.0, abs=1e-9)


def test_a_latency_inside_the_window_still_catches_it():
    assert _run(OrderRules(latency_ms=20))["stats"]["pnl"] == pytest.approx(5.0)


def test_fees_are_paid_on_every_leg():
    markets = {role: Market(m.symbol, m.base, m.quote, fee_pct=0.1) for role, m in MARKETS.items()}
    s = _run(markets=markets)["stats"]
    assert s["pnl"] == pytest.approx(1000 * (1.005 * 0.999 ** 3 - 1), rel=1e-6)
    assert s["fees"] > 2.9


def test_no_more_than_the_size_at_the_best_price_fills():
    result = _run(frames=_frames(bid_qty=40.0))
    sell = result["cycles"][0]["legs"][2]
    assert sell["status"] == "partial" and sell["filled"] == pytest.approx(40.0) and sell["reason"] == "size"
    assert result["stats"]["partial"] == 1


def test_a_leg_the_account_cannot_pay_for_is_cut_to_its_balance():
    result = _run(OrderRules(balances={"USDT": 500.0}))
    first = result["cycles"][0]["legs"][0]
    assert first["status"] == "partial" and first["reason"] == "balance" and first["filled"] == pytest.approx(5.0)
    assert result["balances"]["end"]["USDT"] == pytest.approx(50 * 10.05)
    assert result["balances"]["end"]["BTC"] == pytest.approx(0.0)


def test_one_cycle_is_in_flight_at_a_time():
    frames = _frames(window_ms=300)
    frames["bnbusdt"] = pl.concat([frames["bnbusdt"], pl.DataFrame({
        "time": [1100 * MS], "bid": [10.06], "ask": [10.06], "bid_qty": [None]},
        schema_overrides={"bid_qty": pl.Float64})]).sort("time")
    assert _run(OrderRules(latency_ms=200), frames=frames)["stats"]["cycles"] == 1
    assert _run(OrderRules(latency_ms=0), frames=frames)["stats"]["cycles"] == 2


def test_markets_are_inputs_not_parameters():
    assert market_inputs(TRIANGLE) == ["btcusdt", "bnbbtc", "bnbusdt"]
    assert set(script_params(TRIANGLE)) == {"min_bps", "size"}
    assert [i["kind"] for i in describe(TRIANGLE)["inputs"]] == ["quotes"] * 3


def test_a_leg_that_cannot_follow_the_one_before_says_so():
    code = TRIANGLE.replace("buy(bnbbtc)", "sell(bnbbtc)")
    with pytest.raises(ValueError, match="Leg 2 sells BNB"):
        simulate_orders(code, _frames(), MARKETS, OrderRules())


def test_a_strategy_must_return_orders():
    code = "def s(a: Quotes) -> Orders:\n    return a.bid > 0\n"
    with pytest.raises(ScriptError, match="returns Orders"):
        simulate_orders(code, {"a": _flat(1.0)}, {"a": Market("A", "A", "USDT")}, OrderRules())


def test_quotes_are_read_from_trades():
    trades = pl.DataFrame({
        "time": [1, 2, 3, 4], "price": [10.0, 10.2, 10.1, 10.3], "buyer_maker": [True, False, True, False]})
    quotes = quotes_from_trades(trades)
    assert quotes.to_dicts() == [
        {"time": 2, "bid": 10.0, "ask": 10.2}, {"time": 3, "bid": 10.1, "ask": 10.2}, {"time": 4, "bid": 10.1, "ask": 10.3}]


def test_unknown_rules_are_refused():
    with pytest.raises(ValueError, match="order_type"):
        OrderRules(order_type="fok")


def test_the_same_prices_are_not_traded_twice():
    frames = _frames(window_ms=300)
    frames["btcusdt"] = pl.DataFrame({"time": [0, 1100 * MS, 1200 * MS, 5000 * MS],
                                      "bid": [100.0] * 4, "ask": [100.0] * 4})
    result = _run(OrderRules(latency_ms=0), frames=frames)
    assert result["stats"]["signals"] == 3 and result["stats"]["cycles"] == 1


def test_a_broken_cycle_sells_what_it_was_left_holding():
    markets = {role: Market(m.symbol, m.base, m.quote, fee_pct=0.1) for role, m in MARKETS.items()}
    result = _run(OrderRules(latency_ms=100), markets=markets)
    cycle = result["cycles"][0]
    assert cycle["status"] == "partial" and result["stats"]["unwinds"] == 1
    (unwind,) = cycle["unwind"]
    assert unwind["market"] == "BNBUSDT" and unwind["side"] == "sell" and unwind["price"] == 10.0
    bnb = 1000 / 100 * 0.999 / 0.1 * 0.999
    assert cycle["pnl"] == pytest.approx(bnb * 10.0 * 0.999 - 1000)
    assert cycle["pnl"] < 0


def test_without_unwinding_leftovers_are_valued_at_mid():
    markets = {role: Market(m.symbol, m.base, m.quote, fee_pct=0.1) for role, m in MARKETS.items()}
    kept = _run(OrderRules(latency_ms=100, unwind=False), markets=markets)
    sold = _run(OrderRules(latency_ms=100), markets=markets)
    assert kept["stats"]["unwinds"] == 0 and "unwind" not in kept["cycles"][0]
    assert kept["stats"]["pnl"] > sold["stats"]["pnl"]


def test_a_worker_gets_the_quotes_as_arrow_and_gives_plain_values():
    import io
    import json

    from tradingkit.backtest.orders import simulate_orders_task

    def ipc(df):
        buffer = io.BytesIO()
        df.write_ipc_stream(buffer)
        return buffer.getvalue()

    result = simulate_orders_task(
        TRIANGLE, {role: ipc(df) for role, df in _frames().items()},
        {role: {"symbol": m.symbol, "base": m.base, "quote": m.quote, "fee_pct": 0.0} for role, m in MARKETS.items()},
        {"latency_ms": 0, "order_type": "ioc_limit", "unknown": 1},
    )
    assert result["stats"]["pnl"] == pytest.approx(5.0)
    json.dumps(result)


def test_a_strategy_over_several_markets_is_not_run_on_one_charts_bars():
    from tradingkit.strategy import run_strategy_script
    with pytest.raises(ScriptError, match="several markets"):
        run_strategy_script(TRIANGLE, [{"timestamp": 0, "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1}])


GENERIC = '''
from itertools import combinations

from chartword import Groups, Markets, Orders, Quotes, Strategy, buy, sell


def pick(markets: Markets, start: str = "USDT") -> Groups:
    by_pair = {frozenset((m.base, m.quote)): m for m in markets}
    assets = sorted({a for m in markets for a in (m.base, m.quote)} - {start})
    groups = []
    for x, y in combinations(assets, 2):
        legs = [by_pair.get(frozenset(pair)) for pair in ((start, x), (x, y), (y, start))]
        if all(legs):
            groups.append(legs)
    return groups


def triangle(a: Quotes, b: Quotes, c: Quotes, start: str = "USDT", fee_pct: float = 0.0,
             min_bps: float = 10, size: float = 1000, max_age_ms: float = 0.0) -> list[Orders]:
    fresh = (np.maximum.reduce([a.age, b.age, c.age]) <= max_age_ms * 1000) if max_age_ms else True
    routes = []
    for path in ([a, b, c], [c, b, a]):
        rate, holding, legs = 1.0, start, []
        for m in path:
            first = not legs
            if m.quote == holding:
                rate, holding = rate / m.ask, m.base
                legs.append(buy(m, spend=size) if first else buy(m))
            else:
                rate, holding = rate * m.bid, m.quote
                legs.append(sell(m, qty=size) if first else sell(m))
        edge = (rate * (1 - fee_pct / 100) ** len(path) - 1) * 1e4
        routes.append(Orders(when=(edge > min_bps) & fresh, legs=legs, score=edge))
    return routes


strategy = Strategy(markets=pick, trade=triangle)
'''


def test_the_strategy_chooses_its_groups_and_finds_the_paying_way_round():
    from tradingkit.backtest import simulate_orders as run
    result = run(GENERIC, _frames(), MARKETS, OrderRules())
    assert result["stats"]["groups"] == 1
    assert result["stats"]["routes"] == 2 and result["stats"]["cycles"] == 1
    cycle = result["cycles"][0]
    assert cycle["route"] == "buy BTCUSDT, buy BNBBTC, sell BNBUSDT"
    assert cycle["pnl"] == pytest.approx(5.0) and cycle["score"] == pytest.approx(50.0)


def test_the_other_way_round_is_found_too():
    from tradingkit.backtest import simulate_orders as run
    frames = _frames()
    frames["bnbusdt"] = pl.DataFrame({"time": [0, 1000 * MS, 1050 * MS, 5000 * MS],
                                      "bid": [10.0, 9.95, 10.0, 10.0], "ask": [10.0, 9.95, 10.0, 10.0]})
    result = run(GENERIC, frames, MARKETS, OrderRules())
    assert result["cycles"][0]["route"] == "buy BNBUSDT, sell BNBBTC, sell BTCUSDT"
    assert result["stats"]["pnl"] > 0


def _universe():
    """BTC/USDT, BNB/BTC, BNB/USDT and ETH/USDT, ETH/BTC: two triangles through USDT. At
    1 s both pay, BNB's by 50 bps and ETH's by 20."""
    frames = _frames()
    frames["ethusdt"] = pl.DataFrame({"time": [0, 1000 * MS, 1050 * MS, 5000 * MS],
                                      "bid": [50.0, 50.1, 50.0, 50.0], "ask": [50.0, 50.1, 50.0, 50.0]})
    frames["ethbtc"] = _flat(0.5, (0, 5000 * MS))
    markets = dict(MARKETS, ethusdt=Market("ETHUSDT", "ETH", "USDT", 0.0), ethbtc=Market("ETHBTC", "ETH", "BTC", 0.0))
    return frames, markets


def test_the_groups_are_what_the_script_chooses():
    from tradingkit.backtest import bindings
    _, markets = _universe()
    assert len(bindings(GENERIC, markets, OrderRules())) == 2
    assert bindings(GENERIC, markets, OrderRules(), {"start": "ETH"}) == [{"a": "ethusdt", "b": "bnbbtc", "c": "bnbusdt"}] or \
        len(bindings(GENERIC, markets, OrderRules(), {"start": "ETH"})) == 1
    with pytest.raises(ValueError, match="no group"):
        bindings(GENERIC, markets, OrderRules(), {"start": "DOGE"})


def test_a_group_of_the_wrong_size_says_so():
    from tradingkit.backtest import bindings
    _, markets = _universe()
    code = GENERIC.replace("groups.append(legs)", "groups.append(legs[:2])")
    with pytest.raises(ValueError, match="A group of 2 markets"):
        bindings(code, markets, OrderRules())


def test_a_group_names_markets_the_strategy_was_given():
    from tradingkit.backtest import bindings
    code = GENERIC.replace("return groups", "return [['DOGEUSDT', 'BTCUSDT', 'BNBUSDT']]")
    with pytest.raises(ScriptError, match="DOGEUSDT"):
        bindings(code, MARKETS, OrderRules())


def test_across_groups_the_best_takes_the_moment():
    from tradingkit.backtest import simulate_orders
    frames, markets = _universe()
    one = simulate_orders(GENERIC, frames, markets, OrderRules(concurrency="one"))
    assert one["stats"]["groups"] == 2 and one["stats"]["routes"] == 4
    assert one["stats"]["cycles"] == 1 and one["cycles"][0]["route"].endswith("sell BNBUSDT")
    each = simulate_orders(GENERIC, frames, markets, OrderRules(concurrency="each"))
    assert each["stats"]["cycles"] == 2
    assert {r["label"] for r in each["routes"] if r["cycles"]} == {
        "buy BTCUSDT, buy BNBBTC, sell BNBUSDT", "buy BTCUSDT, buy ETHBTC, sell ETHUSDT"}


LIST = '''
def cycle(markets: list[Quotes], size: float = 1000, min_bps: float = 10) -> Orders:
    a, b, c = markets
    edge = (c.bid / (a.ask * b.ask) - 1) * 1e4
    return Orders(when=edge > min_bps, legs=[buy(a, spend=size), buy(b), sell(c)], score=edge)
'''


def test_a_strategy_may_read_a_list_of_markets():
    from tradingkit.backtest import simulate_orders
    frames = _frames()
    result = simulate_orders(LIST, {k: frames[k] for k in ("btcusdt", "bnbbtc", "bnbusdt")}, MARKETS, OrderRules())
    assert result["stats"]["cycles"] == 1 and result["stats"]["pnl"] == pytest.approx(5.0)
    assert market_inputs(LIST) == ["markets"]


def _late_feed():
    """BNB/USDT's window of 50 ms on the exchange reaches the bot 100 ms late."""
    frames = _frames()
    bnb = frames["bnbusdt"].with_columns((pl.col("time") + 100 * MS).alias("recv_time"))
    others = {k: f.with_columns(pl.col("time").alias("recv_time")) for k, f in frames.items() if k != "bnbusdt"}
    return {**others, "bnbusdt": bnb}


def test_a_window_seen_only_through_a_late_feed_does_not_pay():
    on_exchange = _run(OrderRules(clock="exchange"), frames=_late_feed())["stats"]
    as_received = _run(OrderRules(clock="recv"), frames=_late_feed())
    assert on_exchange["filled"] == 1 and on_exchange["pnl"] == pytest.approx(5.0)
    assert as_received["stats"]["filled"] == 0
    assert as_received["cycles"][0]["legs"][2]["reason"] == "price moved"


def test_quotes_without_a_time_of_receipt_cannot_be_decided_on_it():
    with pytest.raises(ValueError, match="no time of receipt"):
        _run(OrderRules(clock="recv"))


def test_a_stale_leg_keeps_the_strategy_out():
    from tradingkit.backtest import simulate_orders as run
    assert run(GENERIC, _frames(), MARKETS, OrderRules(), {"max_age_ms": 0})["stats"]["cycles"] == 1
    assert run(GENERIC, _frames(), MARKETS, OrderRules(), {"max_age_ms": 500})["stats"]["cycles"] == 0


def test_unknown_clocks_and_concurrency_are_refused():
    with pytest.raises(ValueError, match="clock"):
        OrderRules(clock="local")
    with pytest.raises(ValueError, match="concurrency"):
        OrderRules(concurrency="many")


def _reader(frames):
    """Quotes in [a, b) and the last one before, as a host gives them."""
    def read(key, a, b):
        df = frames[key].sort("time")
        before = df.filter(pl.col("time") < a).tail(1)
        return pl.concat([before, df.filter((pl.col("time") >= a) & (pl.col("time") < b))], how="diagonal_relaxed")
    return read


@pytest.mark.parametrize("chunk_s", [0.4, 1.0, 3.0, 3600.0])
def test_chunks_trade_as_the_whole_period_does(chunk_s):
    from tradingkit.backtest import simulate_chunked
    rules = OrderRules(latency_ms=20, chunk_s=chunk_s, warmup_s=0)
    whole = _run(OrderRules(latency_ms=20))
    chunked = simulate_chunked(TRIANGLE, MARKETS, _reader(_frames()), 0, 5000 * MS, rules)
    assert chunked["stats"]["cycles"] == whole["stats"]["cycles"] == 1
    assert chunked["stats"]["pnl"] == pytest.approx(whole["stats"]["pnl"])
    assert chunked["windows"]["summary"]["count"] == 1
    assert chunked["windows"]["list"]["status"] == ["filled"]


def test_groups_in_chunks_trade_as_the_whole_period_does():
    from tradingkit.backtest import simulate_chunked, simulate_orders
    frames, markets = _universe()
    whole = simulate_orders(GENERIC, frames, markets, OrderRules(concurrency="each"))
    chunked = simulate_chunked(GENERIC, markets, _reader(frames), 0, 5000 * MS,
                               OrderRules(concurrency="each", chunk_s=0.7, warmup_s=0))
    assert chunked["stats"]["groups"] == 2
    assert chunked["stats"]["cycles"] == whole["stats"]["cycles"]
    assert chunked["stats"]["pnl"] == pytest.approx(whole["stats"]["pnl"])


def test_a_window_reports_how_long_it_stayed_open_and_what_became_of_it():
    w = _run(OrderRules(latency_ms=20))["windows"]
    assert w["summary"]["count"] == 1 and w["summary"]["filled"] == 1
    assert w["summary"]["open_ms_p50"] == pytest.approx(50.0)
    assert w["summary"]["longer_than_latency"] == 1.0
    listed = w["list"]
    assert listed["open"] == [1000 * MS] and listed["open_ms"] == [pytest.approx(50.0)]
    assert listed["status"] == ["filled"] and listed["still_open"] == [False] and listed["best"] == [0.0]
    route = w["routes"][listed["route"][0]]
    assert route["markets"] == ["BTCUSDT", "BNBBTC", "BNBUSDT"] and route["sides"] == ["buy", "buy", "sell"]
    cycle = listed["cycle"][0]
    assert cycle["time"] == 1000 * MS and [leg["status"] for leg in cycle["legs"]] == ["filled"] * 3


def test_a_window_shorter_than_the_latency_shows_as_not_caught():
    result = _run(OrderRules(latency_ms=100))
    s = result["windows"]["summary"]
    assert s["filled"] == 0 and s["partial"] == 1 and s["longer_than_latency"] == 0.0
    route = result["routes"][0]
    assert route["windows"] == 1 and route["caught"] == 0 and route["open_ms_p50"] == pytest.approx(50.0)


def test_the_same_signals_are_traded_at_each_latency_of_the_sweep():
    sweep = _run(OrderRules(latency_ms=20, latency_sweep_ms="100, 0"))["sweep"]
    assert [row["latency_ms"] for row in sweep] == [0.0, 20.0, 100.0]
    assert [row["filled"] for row in sweep] == [1, 1, 0]
    assert sweep[0]["pnl"] == pytest.approx(5.0) and sweep[2]["pnl"] < 5.0


def test_a_sweep_is_a_list_of_milliseconds():
    with pytest.raises(ValueError, match="milliseconds"):
        OrderRules(latency_sweep_ms="fast")
    with pytest.raises(ValueError, match="negative"):
        OrderRules(latency_sweep_ms=[-1])


def test_a_window_best_score_is_taken_inside_it_only():
    when = np.array([False, True, True, False, False, True, False])
    score = np.array([9.0, 1.0, 2.0, 8.0, 7.0, 3.0, 6.0])
    times = np.arange(7) * 10
    windows, run_of = _windows(when, times, score, None, np.flatnonzero(when))
    assert windows["best"].tolist() == [2.0, 3.0]
    assert (windows["close"] - windows["open"]).tolist() == [20, 10]
    assert run_of.tolist() == [0, 0, 1]
    windows, run_of = _windows(when, times, score, (25, 70), np.array([5]))
    assert windows["open"].tolist() == [50] and run_of.tolist() == [0]
    _, run_of = _windows(when, times, score, (15, 70), np.array([2, 5]))
    assert run_of.tolist() == [-1, 0]


def _bot_cycle(time_ms: float = 1000.0) -> pl.DataFrame:
    """The cycle a bot would send in the 50 bps window at 1 s: 1000 USDT round the triangle."""
    return pl.DataFrame({
        "cycle_id": ["c1"] * 3, "time": [int(time_ms * MS)] * 3, "leg": [1, 2, 3],
        "key": ["btcusdt", "bnbbtc", "bnbusdt"], "side": ["buy", "buy", "sell"],
        "price": [100.0, 0.1, 10.05], "qty": [10.0, 100.0, 100.0],
    })


def test_a_bot_s_cycle_is_traded_as_it_was_sent():
    from tradingkit.backtest import replay_chunked
    result = replay_chunked(_bot_cycle(), MARKETS, _reader(_frames()), 0, 5000 * MS, OrderRules(latency_ms=20))
    s = result["stats"]
    assert s["cycles"] == 1 and s["filled"] == 1 and s["pnl"] == pytest.approx(5.0)
    assert result["cycles"][0]["route"] == "buy BTCUSDT, buy BNBBTC, sell BNBUSDT"


def test_a_bot_s_cycle_too_slow_for_its_window_misses_a_leg():
    from tradingkit.backtest import replay_chunked
    result = replay_chunked(_bot_cycle(), MARKETS, _reader(_frames()), 0, 5000 * MS,
                            OrderRules(latency_ms=100, latency_sweep_ms=(0, 20)))
    assert result["stats"]["partial"] == 1
    assert result["cycles"][0]["legs"][2]["reason"] == "price moved"
    assert [r["filled"] for r in result["sweep"]] == [1, 1, 0]


def test_a_bot_s_cycle_on_a_market_without_quotes_says_so():
    from tradingkit.backtest import replay_chunked
    cycle = _bot_cycle().with_columns(pl.col("key").replace({"bnbusdt": "dogeusdt"}))
    with pytest.raises(ValueError, match="dogeusdt"):
        replay_chunked(cycle, MARKETS, _reader(_frames()), 0, 5000 * MS)
