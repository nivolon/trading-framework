import numpy as np
import polars as pl
import pytest

pytest.importorskip("talib")

from tradingkit.indicator import IndicatorContext, load_indicator_plugin


def _ctx(n=120):
    rng = np.random.default_rng(3)
    close = 100 + np.cumsum(rng.normal(0, 1, n))
    df = pl.DataFrame({"timestamp": np.arange(n) * 60, "open": close, "high": close + 1,
                       "low": close - 1, "close": close, "volume": np.full(n, 10.0)})
    return IndicatorContext(df)


@pytest.mark.parametrize("type_, params", [
    ("atr", {"period": 14}),
    ("cci", {"period": 20}),
    ("bbands", {"period": 20, "nbdevup": 2.0, "nbdevdn": 2.0}),
    ("macd", {"fastperiod": 12, "slowperiod": 26, "signalperiod": 9}),
    ("stoch", {"fastk_period": 14, "slowd_period": 3}),
    ("obv", {}),
])
def test_a_talib_indicator_reads_the_columns_it_needs(type_, params):
    values = load_indicator_plugin(type_, {"type": type_, "timeframe": "1m", **params}).compute(_ctx())
    assert len(values) == 120 and np.isfinite(values[-1])


def test_a_parameter_talib_does_not_take_is_named():
    with pytest.raises(ValueError, match="bbands has no parameter std; it takes timeperiod"):
        load_indicator_plugin("bbands", {"type": "bbands", "period": 20, "std": 2}).compute(_ctx())
