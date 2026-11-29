"""
tradingkit.script_api — indicators and strategies written as one function, whose signature
says what it reads, what can be set and what it gives back:

    def custom_rsi(source: Series, period: int = 14) -> Series:
        return ta.rsi(source, timeperiod=period)

    from project.indicators import custom_rsi

    def strategy(bars: Bars, low: float = 30, high: float = 70) -> Signals:
        rsi = custom_rsi(bars.close, period=14)
        return Signals(buy=cross_below(rsi, low), sell=cross_above(rsi, high))

An argument typed `Series` is one series of the market, and which one (close, high, hl2...)
is a parameter the user picks; one typed `Bars` gets every column. Any other argument with
a default is a parameter. The script's function is its last public top-level function.

A strategy over several markets reads each as `Quotes` (or a `list[Quotes]` of any length)
and returns `Orders`. It may also choose which markets to trade together, said in one
line at the end of the script:

    strategy = Strategy(markets=pick, trade=triangle_arbitrage)

`pick` gets a snapshot of the markets given (`Markets`: symbol, base, quote, fee) once and
returns groups of them (`Groups`); `triangle_arbitrage` then runs on each group, the
group's markets filling its market arguments in order. What makes a group is the
script's business: triangles, the same asset on two exchanges, one market each.

Everything a script uses without defining it comes from `chartword`, in a part for each
kind of script, and is better imported from it, so the reader sees what there is and
where it comes from:

    from chartword.bars import Bars, Series, Signals, cross_above      # over a chart's bars
    from chartword.quotes import Orders, Quotes, Strategy, buy, sell   # over several markets' quotes
    from chartword import ta                                           # TA-Lib, for any script

Other scripts are imported by name: `from project.indicators import custom_rsi` gives the
function of the project's custom_rsi.py, `from builtin.indicators import rsi` a built-in.
The caller that knows the project attaches what a script imports with `bundle()`, so the
code still travels as one string, and `run_script` installs it while the script runs.

Scripts written the older way (assign `result`, append to `signals`) still run as before.
"""
from __future__ import annotations

import ast
import contextlib
import importlib.abc
import importlib.util
import json
import sys
import types
from typing import Any

import numpy as np

#: The series a `Series` argument can be, as the user picks it.
COLUMNS = ("close", "open", "high", "low", "volume", "hl2", "hlc3", "ohlc4")

#: Packages a script imports other scripts from.
PROJECT_PACKAGES = {"indicators": "indicator", "strategies": "strategy"}

_BUNDLE_MARK = "# tradingkit:modules "


class Series(np.ndarray):
    """One value per bar, oldest first: the type of an indicator's input and output.

    It is a type to write in the function's signature, never called:

        def rsi(source: Series, period: int = 14) -> Series:
            return ta.rsi(source, timeperiod=period)

    - `source: Series` is an input: one series of the chart's market, close by default;
      whoever adds the indicator to a chart picks which (close, open, high, low, volume,
      hl2, hlc3, ohlc4).
    - `-> Series` says the function gives back one value per bar, drawn as a line.

    Inside the function the value is a numpy array, so `source * 2`, `np.log(source)` and
    `source > 50` all work bar by bar."""


class Bars:
    """Every column of the chart's bars at once: the type of an input that needs more than
    one series.

        def strategy(bars: Bars, period: int = 14) -> Signals:
            atr = ta.atr(bars.high, bars.low, bars.close, timeperiod=period)

    `bars.close`, `bars.open`, `bars.high`, `bars.low`, `bars.volume`, `bars.time` (bar
    start, Unix seconds), `bars.hl2`, `bars.hlc3`, `bars.ohlc4` are numpy arrays of the
    same length; `len(bars)` is the number of bars."""

    def __init__(self, columns: dict[str, np.ndarray]) -> None:
        self._columns = dict(columns)

    def __getattr__(self, name: str) -> np.ndarray:
        columns = self.__dict__.get("_columns", {})
        if name in columns:
            return columns[name]
        if name in ("hl2", "hlc3", "ohlc4"):
            return series_of(columns, name)
        raise AttributeError(f"bars has no column {name!r}; it has {', '.join(columns)}")

    def __getitem__(self, name: str) -> np.ndarray:
        return getattr(self, name)

    def __len__(self) -> int:
        return len(self._columns.get("close", ()))

    @property
    def time(self) -> np.ndarray:
        return self._columns["timestamp"]

    @property
    def columns(self) -> list[str]:
        return list(self._columns)


class Signals:
    """What a strategy over a chart's bars gives back: on which bars to buy, sell or close.

        def ema_cross(bars: Bars, fast: int = 9, slow: int = 21) -> Signals:
            ...
            return Signals(buy=cross_above(f, s), sell=cross_below(f, s))

    Each of buy, sell and exit is True or False per bar, or left out for never; exit
    closes a position without opening another. `-> Signals` in the signature says the
    script is such a strategy."""

    def __init__(self, buy: Any = None, sell: Any = None, exit: Any = None) -> None:
        self.when = {kind: when for kind, when in (("buy", buy), ("sell", sell), ("exit", exit)) if when is not None}

    def events(self, length: int) -> list[tuple[int, str]]:
        """(bar index, kind) of every signal, in time order."""
        found = []
        for kind, when in self.when.items():
            flags = np.asarray(when, dtype=bool)
            if flags.shape != (length,):
                raise ValueError(f"Signals({kind}=...) has {flags.size} values for {length} bars")
            found.extend((int(i), kind) for i in np.flatnonzero(flags))
        return sorted(found)


class Quotes:
    """One market's best bid and ask: the type of a market input of a strategy over
    several markets, such as `def triangle(a: Quotes, b: Quotes, c: Quotes) -> Orders`.

    The best bid and ask of one market at every change, oldest first: `time`, `bid`,
    `ask`, `bid_qty`, `ask_qty` (NaN where the size is unknown), `mid`, `spread`, and `age`:
    how long ago, in microseconds, this market's quote last changed. A strategy reading
    several markets gets them on one timeline: every array is as long as the others, each
    value the one in force at that moment."""

    def __init__(self, columns: dict[str, np.ndarray], symbol: str = "", base: str = "", quote: str = "") -> None:
        self._columns = dict(columns)
        self.symbol, self.base, self.quote = symbol, base, quote

    def __getattr__(self, name: str) -> np.ndarray:
        columns = self.__dict__.get("_columns", {})
        if name in columns:
            return columns[name]
        if name == "mid":
            return (columns["bid"] + columns["ask"]) / 2
        if name == "spread":
            return columns["ask"] - columns["bid"]
        raise AttributeError(f"quotes have no {name!r}; they have time, bid, ask, bid_qty, ask_qty, mid, spread, age")

    def __len__(self) -> int:
        return len(self._columns.get("time", ()))


class Leg:
    """One order of a cycle: buy or sell the base of `market`. `spend` is how much of the
    quote a buy pays, `qty` how much of the base a sell sells; leave both out after the
    first leg and the leg trades what the leg before it is expected to give."""

    def __init__(self, side: str, market: Any, spend: float | None = None, qty: float | None = None) -> None:
        if not isinstance(market, Quotes):
            raise TypeError(f"{side}() takes a market the strategy reads, typed Quotes")
        self.side, self.market, self.spend, self.qty = side, market, spend, qty


def buy(market: Quotes, spend: float | None = None) -> Leg:
    """Buy the base of `market`, paying `spend` of its quote asset."""
    return Leg("buy", market, spend=spend)


def sell(market: Quotes, qty: float | None = None) -> Leg:
    """Sell `qty` of the base of `market` for its quote asset."""
    return Leg("sell", market, qty=qty)


class Orders:
    """What a strategy over several markets gives back: when to send which orders at once.

    On the moments `when` is True every leg is sent at once, as a bot that holds all the
    assets does; with `score`, the best scored route goes first when several want to
    trade. `-> Orders` (or `-> list[Orders]`) in the signature says the script is such a
    strategy.

        return Orders(when=edge > 0.0005, legs=[buy(btcusdt, spend=1000), buy(bnbbtc), sell(bnbusdt)])
    """

    def __init__(self, when: Any, legs: list[Leg], score: Any = None) -> None:
        if not legs:
            raise ValueError("Orders needs at least one leg")
        if legs[0].spend is None and legs[0].qty is None:
            raise ValueError("The first leg needs an amount: buy(market, spend=...) or sell(market, qty=...)")
        self.when = np.asarray(when, dtype=bool)
        self.legs = list(legs)
        #: How good each moment is: when several routes want to trade at once and only one
        #: may, the best scored goes. None scores every moment 0.
        self.score = None if score is None else np.asarray(score, dtype=np.float64)


class MarketInfo:
    """One market of the snapshot a choosing function gets, before any price: `symbol`,
    `base`, `quote`, `fee_pct`, `exchange`, and `key`, how the backtest knows it."""

    def __init__(self, key: str, symbol: str, base: str, quote: str, fee_pct: float = 0.0, exchange: str = "") -> None:
        self.key, self.symbol, self.base, self.quote, self.fee_pct, self.exchange = key, symbol, base, quote, fee_pct, exchange

    def __repr__(self) -> str:
        return f"MarketInfo({self.symbol}: {self.base}/{self.quote}{f' on {self.exchange}' if self.exchange else ''})"


class Markets(list):
    """Every market a strategy may trade, before any price: the type of the input of the
    function that chooses which to trade together.

        def pick(markets: Markets, start: str = "USDT") -> Groups:
            ...

    A list of MarketInfo (symbol, base, quote, fee_pct, exchange): the markets ticked in
    the backtest."""


class Groups(list):
    """What the function choosing markets gives back: which markets to trade together.

    A list of groups, each a list of markets (MarketInfo, or their symbols), such as every
    triangle; the strategy then runs on each group, its markets as the strategy's market
    inputs, in order. `-> Groups` in the signature says what the function is for; the
    `Strategy(markets=..., trade=...)` line says it is used."""


class Strategy:
    """Which function chooses the markets to trade together and which trades each group:

        strategy = Strategy(markets=pick, trade=triangle_arbitrage)

    The backtest calls `markets` once with every market given, then `trade` on each
    group it returns, the group's markets as `trade`'s market arguments, in order."""

    def __init__(self, trade: Any, markets: Any = None) -> None:
        self.trade, self.markets = trade, markets


def cross_above(a: Any, b: Any) -> np.ndarray:
    """True on the bars where `a` goes from at or below `b` to above it."""
    a, b = _pair(a, b)
    out = np.zeros(len(a), dtype=bool)
    out[1:] = (a[1:] > b[1:]) & (a[:-1] <= b[:-1])
    return out


def cross_below(a: Any, b: Any) -> np.ndarray:
    """True on the bars where `a` goes from at or above `b` to below it."""
    a, b = _pair(a, b)
    out = np.zeros(len(a), dtype=bool)
    out[1:] = (a[1:] < b[1:]) & (a[:-1] >= b[:-1])
    return out


def _pair(a: Any, b: Any) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(a, dtype=np.float64)
    b = np.broadcast_to(np.asarray(b, dtype=np.float64), a.shape)
    return a, b


def series_of(columns: dict[str, np.ndarray], name: str) -> np.ndarray:
    if name in columns:
        return columns[name]
    o, h, l, c = (columns[k] for k in ("open", "high", "low", "close"))
    if name == "hl2":
        return (h + l) / 2
    if name == "hlc3":
        return (h + l + c) / 3
    if name == "ohlc4":
        return (o + h + l + c) / 4
    raise ValueError(f"{name!r} is not a series of the bars; pick one of {', '.join(COLUMNS)}")


# ── Reading a script without running it ──────────────────────────────────────

def _tree(code: str) -> ast.Module | None:
    try:
        return ast.parse(code)
    except SyntaxError:
        return None


def _public(tree: ast.Module) -> list[ast.FunctionDef]:
    return [n for n in tree.body if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")]


def _wiring(tree: ast.Module) -> dict[str, str]:
    """The functions a `Strategy(markets=..., trade=...)` line at the top level names."""
    for node in tree.body:
        value = node.value if isinstance(node, (ast.Assign, ast.Expr)) else None
        if isinstance(value, ast.Call) and _annotation(value.func) == "Strategy":
            named = dict(zip(("trade", "markets"), value.args))
            named.update({k.arg: k.value for k in value.keywords if k.arg})
            return {k: v.id for k, v in named.items() if isinstance(v, ast.Name)}
    return {}


def _defined(tree: ast.Module, name: str | None) -> ast.FunctionDef | None:
    return next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name), None) if name else None


def _entry(tree: ast.Module) -> ast.FunctionDef | None:
    wired = _defined(tree, _wiring(tree).get("trade"))
    if wired:
        return wired
    defs = [n for n in _public(tree) if _annotation(n.returns) != "Groups"]
    return defs[-1] if defs else None


def _picker(tree: ast.Module) -> ast.FunctionDef | None:
    return _defined(tree, _wiring(tree).get("markets"))


def picker_name(code: str) -> str | None:
    """The function that chooses which markets to trade together, if the script has one."""
    tree = _tree(code)
    picker = _picker(tree) if tree else None
    return picker.name if picker else None


def _writes_result(tree: ast.Module) -> bool:
    """An older script: it assigns `result` or calls something (signals.append) at the top."""
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, (ast.AugAssign, ast.AnnAssign)) else []
        if any(isinstance(t, ast.Name) and t.id in ("result", "signals") for t in targets):
            return True
        if isinstance(node, (ast.For, ast.While, ast.If, ast.With)) or (
            isinstance(node, ast.Expr) and not isinstance(node.value, ast.Constant)
        ):
            return True
    return False


def is_function_script(code: str) -> bool:
    tree = _tree(code)
    return bool(tree and _entry(tree) and not _writes_result(tree))


def entry_name(code: str) -> str | None:
    tree = _tree(code)
    entry = _entry(tree) if tree else None
    return entry.name if entry else None


def _annotation(node: ast.expr | None) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Subscript) and _annotation(node.value) in ("list", "List", "Sequence"):
        return f"list[{_annotation(node.slice)}]"
    return ""


_MARKET_TYPES = ("Quotes", "list[Quotes]")
_INPUT_TYPES = ("Series", "Bars", "Markets", *_MARKET_TYPES)


_TYPE_NAMES = {"int": "int", "float": "float", "bool": "bool", "str": "str"}
_VALUE_TYPES = {bool: "bool", int: "int", float: "float", str: "str"}


def _arguments(entry: ast.FunctionDef) -> list[tuple[str, str, Any, bool]]:
    """(name, annotation, default, has_default) of each argument."""
    args = entry.args.posonlyargs + entry.args.args
    defaults = [None] * (len(args) - len(entry.args.defaults)) + list(entry.args.defaults)
    found = []
    for arg, default in zip(args, defaults):
        found.append((arg.arg, _annotation(arg.annotation), *_literal(default)))
    for arg, default in zip(entry.args.kwonlyargs, entry.args.kw_defaults):
        found.append((arg.arg, _annotation(arg.annotation), *_literal(default)))
    return found


def _literal(node: ast.expr | None) -> tuple[Any, bool]:
    if node is None:
        return None, False
    try:
        return ast.literal_eval(node), True
    except ValueError:
        return None, False


def function_params(code: str) -> dict[str, dict[str, Any]]:
    """The parameters a function script's signature declares, as `__params__` would."""
    tree = _tree(code)
    entry = _entry(tree) if tree else None
    if not entry:
        return {}
    params: dict[str, dict[str, Any]] = {}
    picker = _picker(tree)
    arguments = _arguments(entry) + [a for a in (_arguments(picker) if picker else []) if a[0] not in {x[0] for x in _arguments(entry)}]
    for name, annotation, default, has_default in arguments:
        if annotation in ("Bars", "Markets", *_MARKET_TYPES):
            continue
        if annotation == "Series":
            params[name] = {"type": "str", "default": default if has_default else "close",
                            "options": list(COLUMNS), "input": True}
            continue
        type_ = _TYPE_NAMES.get(annotation) or _VALUE_TYPES.get(type(default), "str")
        spec: dict[str, Any] = {"type": type_}
        if has_default:
            spec["default"] = default
        else:
            spec["required"] = True
        params[name] = spec
    return params


def describe(code: str) -> dict[str, Any] | None:
    """What the editor shows over a function script: its inputs, parameters and output."""
    tree = _tree(code)
    entry = _entry(tree) if tree else None
    if not entry or _writes_result(tree):
        return None
    inputs, params = [], []
    for name, annotation, default, has_default in _arguments(entry):
        if annotation in _INPUT_TYPES:
            kind = "quotes" if annotation in _MARKET_TYPES else annotation.lower()
            inputs.append({"name": name, "kind": kind, **({"many": True} if annotation == "list[Quotes]" else {}),
                           **({"default": default} if has_default else {})})
        else:
            params.append({"name": name, "type": _TYPE_NAMES.get(annotation) or _VALUE_TYPES.get(type(default), "any"),
                           **({"default": default} if has_default else {})})
    picker = _picker(tree)
    return {"name": entry.name, "inputs": inputs, "params": params,
            "output": _annotation(entry.returns) or "", "imports": project_imports(code),
            **({"picks": picker.name} if picker else {})}


def project_imports(code: str) -> list[dict[str, str]]:
    """The scripts of the project a script imports: [{"type": "indicator", "name": "custom_rsi"}]."""
    tree = _tree(code)
    if not tree:
        return []
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            parts = node.module.split(".")
            if parts[0] == "project" and len(parts) == 2 and parts[1] in PROJECT_PACKAGES:
                found += [{"type": PROJECT_PACKAGES[parts[1]], "name": alias.name} for alias in node.names]
            elif parts[0] == "project" and len(parts) == 3 and parts[1] in PROJECT_PACKAGES:
                found.append({"type": PROJECT_PACKAGES[parts[1]], "name": parts[2]})
            elif node.module == "project":
                found += [{"type": PROJECT_PACKAGES[alias.name], "name": "*"} for alias in node.names if alias.name in PROJECT_PACKAGES]
    return found


# ── Imports ──────────────────────────────────────────────────────────────────

def bundle(code: str, modules: dict[str, str]) -> str:
    """`code` with the scripts it imports attached, keyed 'indicators.custom_rsi'. They go
    after it, so the script's own line numbers stay as written."""
    if not modules:
        return code
    return f"{code.rstrip()}\n{_BUNDLE_MARK}{json.dumps(modules)}\n"


def unbundle(code: str) -> tuple[str, dict[str, str]]:
    at = code.rfind(f"\n{_BUNDLE_MARK}")
    if at < 0:
        return code, {}
    try:
        modules = json.loads(code[at + len(_BUNDLE_MARK) + 1:])
    except ValueError:
        return code, {}
    return code[:at + 1], modules


def script_globals() -> dict[str, Any]:
    """What every script can use without importing it."""
    import math

    from tradingkit.indicator import _ta_ns
    return {
        "np": np, "ta": _ta_ns, "math": math, "Series": Series, "Bars": Bars, "Signals": Signals,
        "cross_above": cross_above, "cross_below": cross_below,
        "Quotes": Quotes, "Orders": Orders, "buy": buy, "sell": sell,
        "Markets": Markets, "Groups": Groups, "MarketInfo": MarketInfo, "Strategy": Strategy,
    }


#: Names a script has without importing them that come from elsewhere than chartword.
_STDLIB_IMPORTS = {"np": "import numpy as np", "math": "import math"}


def _bound(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names |= {(a.asname or a.name).split(".")[0] for a in node.names}
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names |= {n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)}
    return names


def implicit_names(code: str) -> list[str]:
    """What a script uses from chartword (or numpy, math) without importing it."""
    tree = _tree(unbundle(code)[0])
    if tree is None:
        return []
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    return sorted((used & set(script_globals())) - _bound(tree))


def add_chartword_imports(code: str) -> str:
    """The script with an import of everything it uses from chartword without importing
    it, so a reader sees where each name comes from."""
    missing = implicit_names(code)
    if not missing:
        return code
    source, modules = unbundle(code)
    tree = _tree(source)
    lines = source.split("\n")
    stdlib = [_STDLIB_IMPORTS[n] for n in missing if n in _STDLIB_IMPORTS]
    by_module: dict[str, list[str]] = {}
    for n in missing:
        if n not in _STDLIB_IMPORTS:
            by_module.setdefault(chartword_module_of(n), []).append(n)
    added = list(stdlib)
    for module in sorted(by_module, key=list(CHARTWORD_MODULES).index):
        names = by_module[module]
        existing = next((n for n in tree.body if isinstance(n, ast.ImportFrom) and n.module == module
                         and n.lineno == n.end_lineno), None)
        if existing:
            merged = sorted({a.name if not a.asname else f"{a.name} as {a.asname}" for a in existing.names} | set(names))
            lines[existing.lineno - 1] = f"from {module} import {', '.join(merged)}"
        else:
            added.append(f"from {module} import {', '.join(sorted(names))}")
    if added:
        first = tree.body[0] if tree.body else None
        skip_docstring = bool(first and isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant)
                              and isinstance(first.value.value, str))
        future = [n for n in tree.body if isinstance(n, ast.ImportFrom) and n.module == "__future__"]
        anchor = future[-1].end_lineno if future else first.end_lineno if skip_docstring else 0
        block = added if anchor == 0 else ["", *added]
        follows = lines[anchor] if anchor < len(lines) else ""
        if follows.strip() and not follows.startswith(("import ", "from ")):
            block = [*block, "", ""]
        elif follows.strip():
            block = [*block]
        lines[anchor:anchor] = block
    return bundle("\n".join(lines), modules) if modules else "\n".join(lines)


#: What each part of chartword gives, and what it is for.
CHARTWORD_MODULES: dict[str, tuple[str, tuple[str, ...]]] = {
    "chartword.bars": ("Indicators and strategies over a chart's bars",
                       ("Bars", "Series", "Signals", "cross_above", "cross_below")),
    "chartword.quotes": ("Strategies over several markets' quotes",
                         ("Quotes", "Orders", "buy", "sell", "Markets", "MarketInfo", "Groups", "Strategy")),
    "chartword": ("Any script", ("ta",)),
}


def chartword_module_of(name: str) -> str:
    return next((module for module, (_, names) in CHARTWORD_MODULES.items() if name in names), "chartword")


def _chartword_module(name: str = "chartword") -> types.ModuleType:
    module = types.ModuleType(name)
    every = script_globals()
    if name == "chartword":
        module.__dict__.update(every)
        module.series_of = series_of
    else:
        module.__dict__.update({k: every[k] for k in CHARTWORD_MODULES[name][1]})
    return module


class _BuiltinIndicators(types.ModuleType):
    """`from builtin.indicators import rsi`: a TA-Lib function that takes `period` too."""

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        from tradingkit.indicator import _ta_ns
        try:
            fn = getattr(_ta_ns, name)
        except AttributeError as exc:
            raise ImportError(f"builtin.indicators has no {name!r}") from exc

        def indicator(*args: Any, **kwargs: Any) -> Any:
            return fn(*(np.asarray(a, dtype=np.float64) for a in args), **kwargs)

        indicator.__name__ = name
        return indicator


class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self, sources: dict[str, str]) -> None:
        self.sources = sources

    def find_spec(self, fullname: str, path: Any = None, target: Any = None):
        root = fullname.split(".")[0]
        if root in ("project", "builtin", "chartword"):
            return importlib.util.spec_from_loader(fullname, self, is_package=fullname.count(".") < 2)
        return None

    def create_module(self, spec):
        name = spec.name
        if name in CHARTWORD_MODULES:
            return _chartword_module(name)
        if name == "builtin.indicators":
            return _BuiltinIndicators(name)
        if name in ("project", "builtin"):
            return types.ModuleType(name)
        parts = name.split(".")
        if parts[0] == "project" and len(parts) == 2:
            return _ProjectPackage(name, parts[1], self)
        if parts[0] == "project" and len(parts) == 3:
            return self.load_script(parts[1], parts[2])
        raise ImportError(f"No module named {name!r}")

    def exec_module(self, module) -> None:
        module.__path__ = getattr(module, "__path__", [])

    def load_script(self, package: str, name: str) -> types.ModuleType:
        key = f"{package}.{name}"
        if key not in self.sources:
            what = PROJECT_PACKAGES.get(package, package).rstrip("s")
            raise ImportError(f"The project has no {what} {name!r}")
        from tradingkit.core.script_errors import run_script
        module = types.ModuleType(f"project.{key}")
        module.__dict__.update(script_globals())
        run_script(self.sources[key], f"<{name}.py>", module.__dict__)
        return module


class _ProjectPackage(types.ModuleType):
    """`project.indicators`: each script of the project by its name, as its function."""

    def __init__(self, name: str, package: str, finder: _Finder) -> None:
        super().__init__(name)
        self.__path__ = []
        self._package = package
        self._finder = finder

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        key = f"{self._package}.{name}"
        if key not in self._finder.sources:
            raise AttributeError(f"The project has no {PROJECT_PACKAGES.get(self._package, self._package)} {name!r}")
        code = self._finder.sources[key]
        if not is_function_script(code):
            raise ImportError(
                f"{name}.py is written the older way (it assigns result); write it as a function to import it, "
                f"e.g. def {name}(source: Series, period: int = 14) -> Series")
        module = self._finder.load_script(self._package, name)
        value = getattr(module, entry_name(code))
        setattr(self, name, value)
        return value


_active: list[_Finder] = []


def imports_for(code: str):
    """The imports a script's run needs: the ones bundled with it, unless a script that
    imports it is already running and has them."""
    return contextlib.nullcontext() if _active else script_modules(unbundle(code)[1])


@contextlib.contextmanager
def script_modules(modules: dict[str, str]):
    """While a script runs: `project.*`, `builtin.*` and `chartword` import from `modules`."""
    saved = {k: v for k, v in sys.modules.items() if k.split(".")[0] in ("project", "builtin", "chartword")}
    for key in saved:
        del sys.modules[key]
    finder = _Finder(modules)
    sys.meta_path.insert(0, finder)
    _active.append(finder)
    try:
        yield
    finally:
        _active.remove(finder)
        sys.meta_path.remove(finder)
        for key in [k for k in sys.modules if k.split(".")[0] in ("project", "builtin", "chartword")]:
            del sys.modules[key]
        sys.modules.update(saved)


# ── Running a function script ────────────────────────────────────────────────

def _call(code: str, columns: dict[str, np.ndarray], params: dict[str, Any], namespace: dict[str, Any] | None = None,
          inputs: dict[str, Any] | None = None) -> Any:
    with imports_for(code):
        return _call_entry(unbundle(code)[0], columns, params, namespace, inputs)


def _call_entry(code: str, columns: dict[str, np.ndarray], params: dict[str, Any], namespace: dict[str, Any] | None,
                inputs: dict[str, Any] | None = None, pick: bool = False) -> Any:
    from tradingkit.core.script_ast import resolve_params
    from tradingkit.core.script_errors import ScriptError, run_script

    scope = {**script_globals(), **(namespace or {})}
    run_script(code, "<script>", scope)
    tree = _tree(code)
    entry = _picker(tree) if pick else _entry(tree)
    fn = scope[entry.name]
    values = {**resolve_params(code), **(params or {})}
    bars = Bars(columns) if columns else None
    kwargs = {}
    for name, annotation, default, has_default in _arguments(entry):
        if inputs and name in inputs:
            kwargs[name] = inputs[name]
        elif annotation in _MARKET_TYPES:
            raise ScriptError(f"{entry.name}() reads the market {name}: choose which market it is")
        elif annotation == "Markets":
            raise ScriptError(f"{entry.name}() chooses from markets: give it the markets to choose from")
        elif annotation == "Bars":
            kwargs[name] = bars
        elif annotation == "Series":
            kwargs[name] = series_of(columns, values.get(name, default if has_default else "close"))
        elif name in values:
            kwargs[name] = values[name]
        elif not has_default:
            raise ScriptError(f"{entry.name}() needs a value for {name}")
    try:
        return fn(**kwargs)
    except ScriptError:
        raise
    except Exception as exc:
        import traceback
        lines = [f.lineno for f in traceback.extract_tb(exc.__traceback__) if f.filename == "<script>"]
        line = lines[-1] if lines else None
        where = f"Line {line}: " if line else ""
        raise ScriptError(f"{where}{type(exc).__name__}: {exc}", line) from exc


def call_indicator(code: str, columns: dict[str, np.ndarray], params: dict[str, Any],
                   namespace: dict[str, Any] | None = None) -> Any:
    """The series a function indicator gives: an array, or a dict of named arrays."""
    result = _call(code, columns, params, namespace)
    if isinstance(result, dict):
        return {k: np.asarray(v, dtype=np.float64) for k, v in result.items()}
    if isinstance(result, tuple):
        return np.asarray(result[0], dtype=np.float64)
    return np.asarray(result, dtype=np.float64)


def call_strategy(code: str, columns: dict[str, np.ndarray], params: dict[str, Any]) -> list[tuple[int, str]]:
    """(bar index, 'buy' | 'sell' | 'exit') of every signal a function strategy gives."""
    result = _call(code, columns, params)
    length = len(columns["close"])
    if result is None:
        return []
    if isinstance(result, Signals):
        return result.events(length)
    values = np.asarray(result, dtype=np.float64)
    return [(int(i), "buy" if values[i] > 0 else "sell") for i in np.flatnonzero(np.nan_to_num(values))]


def call_orders(code: str, inputs: dict[str, Quotes], params: dict[str, Any]) -> list[Orders]:
    """The routes a strategy over several markets gives, each market by the argument it
    fills: one Orders, or several, such as both ways round a triangle."""
    from tradingkit.core.script_errors import ScriptError
    result = _call(code, {}, params, inputs=inputs)
    routes = list(result) if isinstance(result, (list, tuple)) else [result]
    if not all(isinstance(r, Orders) for r in routes):
        raise ScriptError("A strategy over several markets returns Orders(when=..., legs=[...]), or a list of them")
    first = next(iter(inputs.values()))
    length = len(first[0] if isinstance(first, (list, tuple)) else first)
    for r in routes:
        if r.when.shape not in ((length,), ()):
            raise ScriptError(f"Orders(when=...) has {r.when.size} values for {length} moments")
        if r.when.shape == ():
            r.when = np.full(length, bool(r.when))
        if r.score is not None and r.score.shape not in ((length,), ()):
            raise ScriptError(f"Orders(score=...) has {r.score.size} values for {length} moments")
    return routes


def market_inputs(code: str) -> list[str]:
    """The arguments of a strategy that are markets it reads as quotes, one each or a
    list of any length (see list_input)."""
    tree = _tree(code)
    entry = _entry(tree) if tree else None
    if not entry:
        return []
    return [name for name, annotation, _, _ in _arguments(entry) if annotation in _MARKET_TYPES]


def list_input(code: str) -> str | None:
    """The argument of a strategy that reads a list of markets, if it has one."""
    tree = _tree(code)
    entry = _entry(tree) if tree else None
    found = [name for name, annotation, _, _ in (_arguments(entry) if entry else []) if annotation == "list[Quotes]"]
    return found[0] if found else None


def call_pick(code: str, markets: list[MarketInfo], params: dict[str, Any]) -> list[list[str]]:
    """The groups of markets, as keys, the script's function returning Groups chooses
    from `markets`. A group names its markets as MarketInfo, keys or symbols."""
    from tradingkit.core.script_errors import ScriptError
    tree = _tree(unbundle(code)[0])
    picker = _picker(tree) if tree else None
    if not picker:
        raise ScriptError("The strategy names no function choosing its markets: Strategy(markets=..., trade=...)")
    arg = next((name for name, annotation, _, _ in _arguments(picker) if annotation == "Markets"), None)
    if not arg:
        raise ScriptError(f"{picker.name}() needs an argument typed Markets to choose from")
    by_key = {m.key: m.key for m in markets} | {m.symbol: m.key for m in markets}
    with imports_for(code):
        result = _call_entry(unbundle(code)[0], {}, params, None, inputs={arg: Markets(markets)}, pick=True)
    groups = []
    for group in result or []:
        if isinstance(group, (MarketInfo, str)):
            group = [group]
        keys = []
        for item in group:
            name = item.key if isinstance(item, MarketInfo) else str(item)
            if name not in by_key:
                raise ScriptError(f"{picker.name}() chose {name!r}, which is not one of the markets given")
            keys.append(by_key[name])
        if keys:
            groups.append(keys)
    return groups


__all__ = [
    "Bars", "COLUMNS", "Groups", "Leg", "MarketInfo", "Markets", "Orders", "Quotes", "Series", "Signals", "Strategy", "buy",
    "CHARTWORD_MODULES", "add_chartword_imports", "bundle", "chartword_module_of", "implicit_names", "call_indicator", "call_orders", "call_pick", "call_strategy", "list_input", "market_inputs",
    "picker_name", "sell",
    "cross_above", "cross_below", "describe", "entry_name", "function_params", "imports_for",
    "is_function_script", "project_imports", "script_globals", "script_modules", "unbundle",
]
