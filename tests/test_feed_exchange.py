from tradingkit.collector import connection_storage, set_feed_exchange
from tradingkit.source import ScriptSource

CODE = '''
class S(DataSource):
    streams = {"candles": Stream(table="candles", step=60,
                                 columns={"timestamp": int, "open": float, "high": float,
                                          "low": float, "close": float, "volume": float})}
'''
CONN = {"name": "c", "project": "p", "source": "mine.py", "symbol": "X", "config": {}}


def test_without_a_rule_the_exchange_is_the_source_file_name():
    assert connection_storage(CONN, ScriptSource(code=CODE)).exchange == "mine"


def test_a_rule_names_the_exchange_and_sees_the_source_code():
    seen = []

    def rule(conn, source):
        seen.append(source.code)
        return f"{conn['source'].removesuffix('.py')}@{conn['project']}"

    set_feed_exchange(rule)
    try:
        storage = connection_storage(CONN, ScriptSource(code=CODE))
        assert storage.exchange == "mine@p" and storage.filters["exchange"] == "mine@p"
        assert seen == [CODE]
    finally:
        set_feed_exchange(None)


def test_a_rule_that_returns_nothing_leaves_the_file_name():
    set_feed_exchange(lambda conn, source: None)
    try:
        assert connection_storage(CONN, ScriptSource(code=CODE)).exchange == "mine"
    finally:
        set_feed_exchange(None)
