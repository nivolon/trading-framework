import asyncio

from tradingkit.collector import DataCollector, set_feed_exchange

CODE = '''
class S(DataSource):
    streams = {"candles": Stream(table="candles", step=60,
                                 columns={"timestamp": int, "open": float, "high": float,
                                          "low": float, "close": float, "volume": float})}
'''


class FakeDB:
    def __init__(self):
        self.rows = {}

    async def ensure_connections_table(self):
        pass

    async def list_connections(self):
        return [dict(c) for c in self.rows.values()]

    async def get_plugin_code(self, project, type_, name):
        return CODE

    async def upsert_connection(self, conn):
        self.rows[conn["name"]] = dict(conn)

    async def delete_connection(self, name):
        self.rows.pop(name, None)


class FakeWorker:
    def __init__(self, conn):
        self.conn = conn
        self.progress = {"state": "live", "worker": conn["name"]}
        self.stopped = False

    async def stop(self):
        self.stopped = True


def collector():
    c = DataCollector(db=FakeDB())
    c.started = []

    async def start_worker(feed, conn):
        conn.pop("_code", None)
        worker = FakeWorker(conn)
        c.started.append(worker)
        c._workers[feed] = worker

    c._start_worker = start_worker
    return c


def conn(name, project, start="", keep=None):
    config = {"keep_days": keep} if keep else {}
    return {"name": name, "project": project, "source": "binance.py", "symbol": "BTCUSDT",
            "timeframe": "1m", "start_date": start, "enabled": True, "config": config}


def test_two_projects_on_one_market_are_one_feed_from_the_earliest_start():
    async def run():
        c = collector()
        await c.add_connection(conn("a_btc", "a", "2026-10-01", keep=30))
        await c.add_connection(conn("b_btc", "b", "2025-01-01"))
        assert len(c._workers) == 1
        running = next(iter(c._workers.values())).conn
        assert running["start_date"] == "2025-01-01"
        assert "keep_days" not in running["config"]
        assert set(c.get_status()) == {"a_btc", "b_btc"}
    asyncio.run(run())


def test_rows_are_trimmed_only_when_every_subscription_limits_them():
    async def run():
        c = collector()
        await c.add_connection(conn("a_btc", "a", keep=30))
        await c.add_connection(conn("b_btc", "b", keep=90))
        assert next(iter(c._workers.values())).conn["config"]["keep_days"] == 90
    asyncio.run(run())


def test_a_feed_goes_on_until_its_last_subscription_goes():
    async def run():
        c = collector()
        await c.add_connection(conn("a_btc", "a"))
        await c.add_connection(conn("b_btc", "b"))
        first = next(iter(c._workers.values()))
        await c.remove_connection("a_btc")
        assert len(c._workers) == 1 and not first.stopped
        assert set(c.get_status()) == {"b_btc"}
        await c.remove_connection("b_btc")
        assert not c._workers and first.stopped
    asyncio.run(run())


def test_private_feeds_of_two_projects_are_collected_apart():
    async def run():
        set_feed_exchange(lambda c, source: f"binance@{c['project']}")
        try:
            c = collector()
            await c.add_connection(conn("a_btc", "a"))
            await c.add_connection(conn("b_btc", "b"))
            assert len(c._workers) == 2
        finally:
            set_feed_exchange(None)
    asyncio.run(run())
