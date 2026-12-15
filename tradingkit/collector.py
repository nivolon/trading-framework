"""
tradingkit.collector — DataCollector

Manages data collection for all enabled connections stored in ClickHouse.
Replaces: launcher.py, orchestrator.py, and all services/*.

One asyncio Task per connection handles:
  - Historical backfill   (batched, concurrent, rate-limited)
  - Realtime streaming    (script realtime(), auto-reconnect)
  - Gap recovery          (ClickHouse lagInFrame SQL, every 60s)
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Self

from tradingkit.core.clickhouse import ClickHouseManager
from tradingkit.core.timeframe import UNIT_SCALE, seconds_to_tf_string
from tradingkit.source import DataSource, ScriptSource

logger = logging.getLogger(__name__)

_CONCURRENCY      = 5
_GAP_INTERVAL     = 60
_BAR_CLOSE_DELAY  = 2.0
_PRUNE_INTERVAL = 3600  # seconds between deletions of rows a connection no longer keeps
_HEALTH_INTERVAL  = 30
_RECONNECT_CD     = 120
_INFLIGHT_TTL     = 180
_MAX_BATCH        = 1440
_MAX_TIME_GAP     = 3600
_MAX_GAP_INTERVAL = 3600  # backoff ceiling: retry at most once an hour once fully backed off
_STALLED_THRESHOLD = 5    # consecutive no-progress cycles before status flips to "stalled"


async def recover_gaps(
    detect: Callable[[], Awaitable[list[dict]]],
    batch:  Callable[[list[dict]], Iterable[dict]],
    fetch:  Callable[[int, int], Awaitable[Any]],
) -> list[Any]:
    """Detect gaps, batch nearby ones together, and fetch each batch. detect(), batch(),
    and fetch() are all supplied by the caller -- this function only owns the
    detect -> batch -> fetch-per-batch orchestration, nothing about what any of the three
    steps actually do. Used here by _ConnectionWorker (ClickHouse-backed) and by
    tradingkit.pipeline.Pipeline (in-memory) -- the two have no source interface or
    storage target in common, so they each supply their own detect/batch/fetch.

    Returns one fetch() result per batch; [] if detect() found no gaps.
    """
    gaps = await detect()
    if not gaps:
        return []
    results = []
    for b in batch(gaps):
        results.append(await fetch(b["start_timestamp"], b["end_timestamp"]))
    return results


# ---------------------------------------------------------------------------
# Where a connection's rows live
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ConnectionStorage:
    """The table a connection writes and the tags its rows carry there."""
    table:         str
    exchange:      str
    symbol:        str
    timeframe:     str
    unit_interval: int     # step between rows, in the source's timestamp unit
    stream_name:   str
    stream:        Any

    @property
    def filters(self) -> dict:
        """Equality filters that select exactly this connection's rows."""
        return {"exchange": self.exchange, "symbol": self.symbol, "timeframe": self.timeframe}


#: `fn(conn, source) -> str | None`: the exchange a connection's rows carry, set by the host
#: with set_feed_exchange; None, or no rule, means the source's file name. A host whose
#: users write their own sources keeps each project's data apart this way, so one project's
#: source never writes rows another project reads as its own.
_feed_exchange: Callable[[dict, DataSource], str | None] | None = None


def set_feed_exchange(rule: Callable[[dict, DataSource], str | None] | None) -> None:
    global _feed_exchange
    _feed_exchange = rule


def connection_config(conn: dict) -> dict:
    config = conn.get("config") or {}
    return json.loads(config) if isinstance(config, str) else dict(config)


def connection_storage(conn: dict, source: DataSource) -> ConnectionStorage:
    """Rows carry the step their stream declares, whatever the connection asks for:
    higher timeframes come from aggregation. A stream that declares none is a one-minute
    one, in the source's own timestamp unit. Read from the source's declarations only, so
    a ScriptSource is never executed for this."""
    exchange = (_feed_exchange(conn, source) if _feed_exchange else None) or (conn.get("source") or "").replace(".py", "")
    stream_name = source.resolve_stream(connection_config(conn).get("stream"))
    stream = source.stream_spec(stream_name)
    scale = UNIT_SCALE.get(source.timestamp_unit, 1)
    unit_interval = stream.step or 60 * scale
    return ConnectionStorage(
        table=stream.table or f"unit_{exchange}", exchange=exchange,
        symbol=conn.get("symbol", ""), timeframe=seconds_to_tf_string(unit_interval // scale),
        unit_interval=unit_interval, stream_name=stream_name, stream=stream,
    )


# ---------------------------------------------------------------------------
# Per-connection worker
# ---------------------------------------------------------------------------

class _ConnectionWorker:
    """
    One asyncio Task per connection (source_script + symbol + timeframe).

    Source scripts declare TABLE_NAME. CH MV aggregation is handled by a separate
    AggregationScript (agg_script), loaded via the 'aggregation' field on the connection.
    Data flows: historical/realtime → insert_unit_batch → raw table → MV → agg tables.

    Progress dict is publicly readable for /api/connections/status.
    """

    def __init__(
        self,
        conn: dict,
        db:   ClickHouseManager,
        source: DataSource,
        live_feed: Any = None,
        agg_script: Any = None,
        *,
        executor:           Any = None,
        on_bar_closed:      Any = None,
        table_allowed:      Any = None,
        concurrency:        int = _CONCURRENCY,
        gap_interval:       int = _GAP_INTERVAL,
        health_interval:    int = _HEALTH_INTERVAL,
        reconnect_cooldown: int = _RECONNECT_CD,
        inflight_ttl:       int = _INFLIGHT_TTL,
        max_gap_interval:   int = _MAX_GAP_INTERVAL,
        stalled_threshold:  int = _STALLED_THRESHOLD,
    ) -> None:
        self._conn       = conn
        self._on_bar_closed = on_bar_closed
        self._table_allowed = table_allowed
        self._db         = db
        self._source     = source
        self._live_feed  = live_feed
        self._agg_script = agg_script
        self._log        = logging.getLogger(f"collector.{conn['name']}")

        if executor is None:
            from tradingkit.executor.local import LocalExecutor
            executor = LocalExecutor()
        self._executor = executor
        self._session: Any = None
        self._gap_wake = asyncio.Event()

        hist_cfg = connection_config(conn)
        storage = connection_storage(conn, source)
        self._exchange = storage.exchange
        self._symbol = storage.symbol
        self._stream_name = storage.stream_name
        self._stream = storage.stream
        self._unit_interval: int = storage.unit_interval
        self._timeframe = storage.timeframe
        if conn.get("timeframe", self._timeframe) != self._timeframe:
            logger.warning(
                f"Connection {conn.get('name')!r}: timeframe {conn['timeframe']!r} ignored, "
                f"stream {self._stream_name!r} is collected as {self._timeframe} rows"
            )
        self._start_date    = conn.get("start_date") or None
        self._batch_size    = int(hist_cfg.get("batch_size",    1440))
        # How much history the connection keeps: rows older than this many days are deleted
        # and never fetched again. 0 keeps everything.
        self._keep_days     = float(hist_cfg.get("keep_days") or 0)
        self._prune_interval = float(hist_cfg.get("prune_interval_s", _PRUNE_INTERVAL))
        self._last_prune: float | None = None  # monotonic time; None until the first prune

        # Per-connection timing overrides from config JSON. Rate limiting and gap
        # batching are NOT here -- they live on the source (DataSource.rate_limit /
        # batch_gaps), which reads the same config dict, since both are properties of
        # the exchange rather than of this worker.
        self._concurrency        = int(hist_cfg.get("concurrency",          concurrency))
        self._bar_close_delay    = float(hist_cfg.get("bar_close_delay_s",  _BAR_CLOSE_DELAY))
        self._gap_interval       = int(hist_cfg.get("gap_interval_s",       gap_interval))
        self._health_interval    = int(hist_cfg.get("health_interval_s",    health_interval))
        self._reconnect_cooldown = int(hist_cfg.get("reconnect_cooldown_s", reconnect_cooldown))
        self._inflight_ttl       = int(hist_cfg.get("inflight_ttl_s",       inflight_ttl))
        self._max_gap_interval   = int(hist_cfg.get("max_gap_interval_s",   max_gap_interval))
        self._stalled_threshold  = int(hist_cfg.get("stalled_threshold",    stalled_threshold))

        self._last_row_ts: float | None = None
        self._last_reconnect: float = 0.0
        self._inflight: dict[tuple, float] = {}
        self._gap_failures: int = 0
        self._status_before_gap_recovery: str = "starting"
        self._tasks: list[asyncio.Task] = []

        # DataUnit table state (initialized on first insert)
        self._table: str        = storage.table
        self._folds: list       = []
        self._tables_ready: bool = False

        # Public progress — read by DataCollector.get_status()
        self.progress: dict = {
            "status":        "starting",
            "total_batches": 0,
            "done_batches":  0,
            "total_stored":  0,
            "error":         None,
        }

    # ------------------------------------------------------------------ #
    # Lifecycle                                                            #
    # ------------------------------------------------------------------ #

    async def run(self) -> None:
        await self._open_session()
        recovers_history = bool(
            self._start_date and self._stream.history and self._source.has_history()
        )
        if recovers_history:
            try:
                await self._backfill()
            except Exception as e:
                self._log.error(f"Backfill failed: {e}")
                self.progress["error"] = str(e)

        if self._source.has_live():
            self._tasks.append(
                asyncio.create_task(self._stream_realtime(), name=f"rt-{self._conn['name']}")
            )

        if self._stream.step and self._stream.history:
            self._tasks.append(
                asyncio.create_task(self._bar_close_loop(), name=f"close-{self._conn['name']}")
            )

        if recovers_history:
            self._tasks.append(
                asyncio.create_task(self._gap_loop(), name=f"gap-{self._conn['name']}")
            )

        await asyncio.gather(*self._tasks, return_exceptions=True)

    async def _open_session(self) -> Any:
        if self._session is None:
            self._session = await self._executor.open_source(self._source)
        return self._session

    async def stop(self) -> None:
        self.progress["status"] = "stopped"
        for t in self._tasks:
            if not t.done():
                t.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
        if self._session is not None:
            await self._session.close()

    # ------------------------------------------------------------------ #
    # Table setup                                                          #
    # ------------------------------------------------------------------ #

    async def _ensure_tables(self, df: Any) -> None:
        """Idempotent DDL: create raw table + agg tables + MVs on first insert."""
        if self._tables_ready:
            return
        if self._table_allowed is not None and not self._table_allowed(self._table):
            raise PermissionError(f"Sources may not write to table {self._table!r}")
        schema = dict(zip(df.columns, df.dtypes))
        await self._db.ensure_raw_table(self._table, schema, self._stream.updates)
        if self._agg_script is not None and self._agg_script.is_ch_mv():
            # The script is the user's: it runs in the executor's worker, never here.
            try:
                spec = await self._agg_script.spec_for_schema(schema, self._executor)
            except Exception as e:
                self._log.warning(f"Bar aggregation skipped: {e}")
                spec = None
            if spec:
                for bucket_s in spec.buckets:
                    await self._db.ensure_agg_table(self._table, bucket_s, spec.folds)
                    await self._db.ensure_mv(self._table, bucket_s, spec.folds)
                    await self._db.backfill_agg(self._table, bucket_s, spec.folds)
                self._folds = spec.folds
        self._tables_ready = True

    # ------------------------------------------------------------------ #
    # Historical backfill                                                  #
    # ------------------------------------------------------------------ #

    async def _backfill(self) -> None:
        self.progress["status"] = "backfilling"
        start_ts = self._parse_start_ts()
        end_ts   = self._safe_end()

        batch_dur = self._batch_size * self._unit_interval
        batches: list[tuple[int, int, int]] = []
        cur, bn = start_ts, 1
        while cur <= end_ts:
            batch_end = min(cur + batch_dur - self._unit_interval, end_ts)
            batches.append((bn, cur, batch_end))
            cur = batch_end + self._unit_interval
            bn += 1

        total = len(batches)
        self.progress["total_batches"] = total
        self._log.info(f"Backfill: {total} batches for {self._symbol}/{self._timeframe}")

        sem  = asyncio.Semaphore(self._concurrency)
        lock = asyncio.Lock()
        # Derived bars and indicator values are dropped once, from the earliest batch that
        # stored rows: per batch, each drop rewrote everything after it, and they queued.
        stored_from: list[int] = []

        async def _run(bn, bs, be):
            async with sem:
                n = await self._fetch_and_store(bs, be, bn, total, invalidate=False)
                async with lock:
                    self.progress["done_batches"] += 1
                    self.progress["total_stored"] += n
                    if n:
                        stored_from.append(bs)

        try:
            await asyncio.gather(*[_run(*b) for b in batches])
        finally:
            if stored_from and self._table == "candles":
                await self._db.invalidate_derived(
                    self._exchange, self._symbol, min(stored_from), self._timeframe,
                )
        # History that failed outright (an unknown symbol, say) is an error, not "live": a
        # live stream for such a symbol may connect and then never send a row.
        if total and not self.progress["total_stored"] and self.progress["error"]:
            self.progress["status"] = "error"
        else:
            self.progress["status"] = "streaming" if self._source.has_live() else "complete"
        self._log.info(f"Backfill done: {self.progress['total_stored']} rows stored")

    # ------------------------------------------------------------------ #
    # Realtime stream                                                      #
    # ------------------------------------------------------------------ #

    async def _stream_realtime(self) -> None:
        import polars as pl
        if self.progress["status"] != "error":
            self.progress["status"] = "streaming"
        self._log.info(f"Starting realtime stream for {self._symbol}/{self._timeframe}")
        try:
            session = await self._open_session()
            stream = session.stream(
                self._symbol, self._unit_interval,
                on_event=self._on_stream_event, stream=self._stream_name,
            )
            async for row in stream:
                self._last_row_ts = time.time()
                if self.progress["status"] == "error":
                    self.progress["status"], self.progress["error"] = "streaming", None
                df = pl.DataFrame([row])
                await self._ensure_tables(df)
                await self._db.insert_unit_batch(
                    self._table, df, self._exchange, self._symbol, self._timeframe
                )
                if self._live_feed is not None:
                    self._live_feed.publish(self._exchange, self._symbol, self._timeframe, row)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self._log.error(f"Realtime stream error: {e}")
            self.progress["status"] = "error"
            self.progress["error"]  = str(e)

    async def _bar_close_loop(self) -> None:
        """Closes bars by the clock: replaces each finished bar with the exchange's own
        record, then announces it. A stream can miss a bar's last update, and bars in
        history are what a backtest sees, so this is what keeps the two equal."""
        scale = self._scale()
        step  = self._unit_interval / scale
        while True:
            try:
                now = time.time()
                bar_end = (now // step + 1) * step
                await asyncio.sleep(bar_end + self._bar_close_delay - now)
                bar_ts = int((bar_end - step) * scale)
                official = await self._store_official_bar(bar_ts)
                if self._on_bar_closed is not None:
                    await self._on_bar_closed(
                        self._exchange, self._symbol, self._timeframe, bar_ts, official,
                    )
            except asyncio.CancelledError:
                break
            except Exception as e:
                self._log.error(f"Bar close error: {e}")

    async def _store_official_bar(self, bar_ts: int) -> bool:
        try:
            session = await self._open_session()
            df = await session.fetch(
                self._symbol, self._unit_interval, bar_ts, bar_ts, stream=self._stream_name,
            )
            if df.is_empty():
                return False
            await self._ensure_tables(df)
            await self._db.insert_unit_batch(
                self._table, df, self._exchange, self._symbol, self._timeframe,
            )
            await self._db.flush()
            return True
        except Exception as e:
            self._log.warning(f"Official bar {bar_ts} unavailable: {e}")
            return False

    def _on_stream_event(self, event: dict) -> None:
        if event["event"] == "reconnecting":
            self._log.warning(f"Stream lost: {event['error']}")
            self.progress["status"] = "reconnecting"
            self.progress["error"]  = event["error"]
        elif event["event"] == "connected":
            self._log.info("Stream reconnected")
            self.progress["status"] = "streaming"
            self.progress["error"]  = None
            self._gap_wake.set()

    # ------------------------------------------------------------------ #
    # Gap recovery                                                         #
    # ------------------------------------------------------------------ #

    async def _wait_for_gap_cycle(self) -> None:
        """Next cycle comes after the interval, or at once when a stream reconnects, since
        that is exactly when rows have just gone missing."""
        try:
            await asyncio.wait_for(self._gap_wake.wait(), self._current_gap_interval())
        except TimeoutError:
            pass
        self._gap_wake.clear()

    async def _gap_loop(self) -> None:
        while True:
            try:
                await self._wait_for_gap_cycle()
                await self._gap_cycle()
            except asyncio.CancelledError:
                break
            except Exception as e:
                self._log.error(f"Gap recovery error: {e}")
                self._gap_failures += 1

    async def _prune(self) -> None:
        """Delete the rows this connection no longer keeps, at most once per prune interval."""
        # monotonic() counts from boot, so on a machine up for less than an interval a start
        # of 0 would read as "pruned just now": the first prune never waits.
        if not self._keep_days or (
            self._last_prune is not None and time.monotonic() - self._last_prune < self._prune_interval
        ):
            return
        self._last_prune = time.monotonic()
        cutoff = self._keep_from()
        await self._db.delete_unit_rows_before(self._table, self._exchange, self._symbol, cutoff)
        self._log.info(f"Kept {self._keep_days:g} days: rows before {cutoff} deleted")

    async def _gap_cycle(self) -> None:
        """One gap-recovery attempt: overlay status, run it, then either clear the overlay
        (progress made) or escalate it to "stalled" once failures cross the threshold --
        never silently restore an overlay status (gap_recovery/stalled) as if it were the
        connection's real prior state."""
        await self._prune()
        if self.progress["status"] not in ("gap_recovery", "stalled"):
            self._status_before_gap_recovery = self.progress["status"]
        self.progress["status"] = "gap_recovery"

        made_progress = await self._recover_gaps()
        self._gap_failures = 0 if made_progress else self._gap_failures + 1

        if self._gap_failures >= self._stalled_threshold:
            self.progress["status"] = "stalled"
        else:
            self.progress["status"] = self._status_before_gap_recovery

    def _current_gap_interval(self) -> int:
        """Exponential backoff after consecutive no-progress cycles, capped at
        _max_gap_interval -- found via a real deployment where a connection stuck offline
        for hours retried at the same fixed interval forever, generating constant load with
        no signal that anything was actually wrong beyond a slowly growing gap count."""
        if self._gap_failures == 0:
            return self._gap_interval
        return min(self._gap_interval * (2 ** self._gap_failures), self._max_gap_interval)

    async def _recover_gaps(self) -> bool:
        """Returns whether this cycle made progress: True if there were no gaps to begin
        with, or at least one attempted batch actually stored rows; False if gaps were
        found, batches were attempted, and none of them stored anything (the source is
        likely unreachable)."""
        start_ts = self._parse_start_ts()
        end_ts   = self._safe_end()
        now = time.time()
        self._inflight = {k: v for k, v in self._inflight.items() if now - v < self._inflight_ttl}

        batches: list[dict] = []

        async def _detect() -> list[dict]:
            gaps = await self._detect_gaps(start_ts, end_ts)
            if gaps:
                self._log.info(f"Found {len(gaps)} gaps in {self._symbol}/{self._timeframe}")
                session = await self._open_session()
                batches.extend(await session.batch_gaps(gaps))
            return gaps

        async def _fetch_batch(bstart: int, bend: int) -> int | None:
            key = (self._symbol, self._timeframe, bstart, bend)
            if key in self._inflight:
                return None
            self._inflight[key] = now
            n = await self._fetch_and_store(bstart, bend, 1, 1)
            self.progress["total_stored"] += n
            return n

        # detect comes from the worker (ClickHouse knows what's missing), batch from the
        # source (the exchange's own limits decide what fits in one request).
        results = await recover_gaps(
            detect=_detect, batch=lambda _: batches, fetch=_fetch_batch,
        )
        if not results:
            return True

        attempted = [n for n in results if n is not None]
        return any(n > 0 for n in attempted) or not attempted

    async def _detect_gaps(self, start_ts: int, end_ts: int) -> list[dict]:
        gaps: list[dict] = []
        try:
            min_ts, max_ts = await self._db.get_unit_range(
                self._table, self._exchange, self._symbol, self._timeframe,
            )
            iv = self._unit_interval
            if min_ts is None:
                missing = (end_ts - start_ts) // iv
                if missing > 0:
                    gaps.append({"start_timestamp": start_ts, "end_timestamp": end_ts,
                                 "missing_rows": missing})
                return gaps

            if min_ts > start_ts:
                missing = (min_ts - start_ts) // iv
                if missing > 0:
                    gaps.append({"start_timestamp": start_ts,
                                 "end_timestamp": min_ts - iv,
                                 "missing_rows": missing})

            middle = await self._db.find_unit_gaps(
                self._table, self._exchange, self._symbol, self._timeframe,
                start_ts, end_ts, unit_interval_s=iv,
            )
            gaps.extend(middle)

            expected_next = max_ts + iv
            if expected_next <= end_ts:
                missing = (end_ts - max_ts) // iv
                if missing > 0:
                    gaps.append({"start_timestamp": int(expected_next),
                                 "end_timestamp": int(end_ts),
                                 "missing_rows": missing})
        except Exception as e:
            self._log.error(f"Gap detection error: {e}")
        return gaps

    # ------------------------------------------------------------------ #
    # Helpers                                                              #
    # ------------------------------------------------------------------ #

    async def _fetch_and_store(
        self, start_ts: int, end_ts: int, batch_num: int, total: int, invalidate: bool = True,
    ) -> int:
        if await self._batch_complete(start_ts, end_ts):
            return 0
        try:
            session = await self._open_session()
            df = await session.fetch(
                self._symbol, self._unit_interval, start_ts, end_ts, stream=self._stream_name,
            )
            if df is None or df.is_empty():
                return 0
            row_count = len(df)
            await self._ensure_tables(df)
            await self._db.insert_unit_batch(
                self._table, df, self._exchange, self._symbol, self._timeframe
            )
            await self._db.flush()
            if invalidate and self._table == "candles":
                await self._db.invalidate_derived(self._exchange, self._symbol, start_ts, self._timeframe)
            if total > 1:
                self._log.debug(
                    f"Batch {batch_num}/{total}: {row_count} rows "
                    f"({batch_num/total*100:.0f}%)"
                )
            return row_count
        except Exception as e:
            self._log.error(f"Batch {batch_num}/{total} failed: {e}")
            self.progress["error"] = str(e)
            return 0

    async def _batch_complete(self, start_ts: int, end_ts: int) -> bool:
        try:
            stored = await self._db.count_unit_rows(
                self._table, self._exchange, self._symbol, self._timeframe, start_ts, end_ts,
            )
            return stored >= (end_ts - start_ts) // self._unit_interval + 1
        except Exception:
            return False

    def _scale(self) -> int:
        """Wall-clock seconds -> this source's timestamp unit. The only place the
        framework needs to know the unit at all: gap and batching arithmetic is
        unit-relative, but comparing `now` against stored timestamps is not."""
        return UNIT_SCALE.get(self._source.timestamp_unit, 1)

    def _parse_start_ts(self) -> int:
        """Where this connection's history starts: its start date, or the oldest row it
        keeps when that is later."""
        raw = int(datetime.fromisoformat(self._start_date).timestamp() * self._scale())
        iv = self._unit_interval
        period_start = (raw // iv) * iv
        start = period_start + iv if period_start < raw else period_start
        return max(start, self._keep_from()) if self._keep_days else start

    def _keep_from(self) -> int:
        iv = self._unit_interval
        oldest = int((time.time() - self._keep_days * 86400) * self._scale())
        return (oldest // iv) * iv

    def _safe_end(self) -> int:
        now = int(time.time() * self._scale())
        iv = self._unit_interval
        return (now // iv) * iv - iv


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

class DataCollector:
    """
    Framework-level data collection manager.

    Reads enabled connections from ClickHouse (connections table).
    Each connection references a source script stored in plugin_library.

    Usage:
        collector = DataCollector(db=db)
        async with collector:
            await serve(web_app)

    Hot-add a new pair at runtime:
        await collector.add_connection({
            "name": "btc_usdt_1m", "project": "my_bot", "source": "whitebit.py",
            "symbol": "BTC_USDT", "timeframe": "1m", "start_date": "2020-01-01T00:00:00Z",
        })
    """

    def __init__(
        self,
        db:        ClickHouseManager,
        live_feed: Any | None = None,
        *,
        executor:           Any = None,
        concurrency:        int = _CONCURRENCY,
        gap_interval:       int = _GAP_INTERVAL,
        health_interval:    int = _HEALTH_INTERVAL,
        reconnect_cooldown: int = _RECONNECT_CD,
        inflight_ttl:       int = _INFLIGHT_TTL,
        max_gap_interval:   int = _MAX_GAP_INTERVAL,
        stalled_threshold:  int = _STALLED_THRESHOLD,
        on_bar_closed:      Any = None,
        table_allowed:      Any = None,
    ) -> None:
        self._db        = db
        self._live_feed = live_feed
        #: `table_allowed(name) -> bool` decides which tables a source's stream may write
        #: to. A stream names its own table, so a host running other people's sources
        #: must keep them out of its own tables.
        #: Executor used to run source scripts. Defaults to in-process (LocalExecutor);
        #: pass SubprocessExecutor() to isolate user-submitted connection scripts.
        self._executor  = executor
        self._timing = {
            "executor": executor,
            "on_bar_closed": on_bar_closed,
            "table_allowed": table_allowed,
            "concurrency": concurrency,
            "gap_interval": gap_interval,
            "health_interval": health_interval,
            "reconnect_cooldown": reconnect_cooldown,
            "inflight_ttl": inflight_ttl,
            "max_gap_interval": max_gap_interval,
            "stalled_threshold": stalled_threshold,
        }
        #: A feed is the rows of one market a worker collects: connections of several
        #: projects that write the same rows (same table, exchange, symbol, timeframe)
        #: are subscriptions to one feed, collected once.
        self._feeds:        dict[tuple, dict[str, dict]] = {}   # feed -> {connection name: connection}
        self._feed_of:      dict[str, tuple]             = {}   # connection name -> feed
        self._workers:      dict[tuple, _ConnectionWorker] = {}
        self._worker_tasks: dict[tuple, asyncio.Task]      = {}
        self._running:      dict[tuple, tuple]             = {}  # feed -> what its worker runs with

    async def start(self) -> None:
        await self._db.ensure_connections_table()
        for conn in await self._db.list_connections():
            if conn.get("enabled"):
                await self._attach(conn, restart=False)
        for feed in list(self._feeds):
            await self._restart_feed(feed)

    async def stop(self) -> None:
        for worker in self._workers.values():
            await worker.stop()
        for task in self._worker_tasks.values():
            if not task.done():
                task.cancel()
        if self._worker_tasks:
            await asyncio.gather(*self._worker_tasks.values(), return_exceptions=True)
        self._workers.clear()
        self._worker_tasks.clear()
        self._running.clear()
        logger.info("DataCollector stopped")

    async def add_connection(self, conn: dict) -> None:
        """Persist to ClickHouse and collect it: a new feed, or one more subscription to a
        feed already collected."""
        await self._db.upsert_connection(conn)
        if conn.get("enabled", True):
            await self._attach(conn)

    async def update_connection(self, name: str, updates: dict) -> None:
        """Update config in ClickHouse and collect with it."""
        await self._detach(name)
        connections = await self._db.list_connections()
        conn = next((c for c in connections if c["name"] == name), None)
        if conn:
            conn.update(updates)
            await self._db.upsert_connection(conn)
            if conn.get("enabled"):
                await self._attach(conn)

    async def remove_connection(self, name: str) -> None:
        """Delete from ClickHouse; its feed goes on while another connection subscribes to it."""
        await self._detach(name)
        await self._db.delete_connection(name)

    def get_status(self) -> dict[str, dict]:
        """Progress of each connection: its feed's."""
        return {name: self._workers[feed].progress for name, feed in self._feed_of.items() if feed in self._workers}

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.stop()

    # -- Feeds -----------------------------------------------------------------

    async def _attach(self, conn: dict, restart: bool = True) -> None:
        name = conn["name"]
        code = await self._db.get_plugin_code(conn.get("project", "default"), "source", conn["source"])
        if not code:
            logger.error(f"Source script not found: project={conn.get('project')} source={conn['source']}")
            return
        try:
            storage = connection_storage(conn, ScriptSource(code=code, config=connection_config(conn)))
        except Exception as e:
            logger.error(f"DataCollector: failed to start {name}: {e}")
            return
        aggregation = (conn.get("aggregation") or "").strip()
        feed = (storage.table, storage.exchange, storage.symbol, storage.timeframe,
                aggregation, conn.get("project", "") if aggregation else "")
        self._feeds.setdefault(feed, {})[name] = {**conn, "_code": code}
        self._feed_of[name] = feed
        if restart:
            await self._restart_feed(feed)

    async def _detach(self, name: str) -> None:
        feed = self._feed_of.pop(name, None)
        if feed is None:
            return
        group = self._feeds.get(feed, {})
        group.pop(name, None)
        if group:
            await self._restart_feed(feed)
        else:
            self._feeds.pop(feed, None)
            await self._stop_feed(feed)

    @staticmethod
    def _effective(group: dict[str, dict]) -> dict:
        """What a feed's worker runs with: the earliest history any subscription asks for,
        and rows kept as long as the longest-keeping one wants them (all of them unless every
        subscription limits it), so no subscription deletes rows another reads."""
        names = sorted(group)
        conn = dict(group[names[0]])
        starts = [c["start_date"] for c in group.values() if c.get("start_date")]
        conn["start_date"] = min(starts) if starts else ""
        keeps = [float(connection_config(c).get("keep_days") or 0) for c in group.values()]
        config = connection_config(conn)
        if all(keeps):
            config["keep_days"] = max(keeps)
        else:
            config.pop("keep_days", None)
        conn["config"] = config
        conn["name"] = names[0] if len(names) == 1 else f"{names[0]}+{len(names) - 1}"
        return conn

    async def _restart_feed(self, feed: tuple) -> None:
        conn = self._effective(self._feeds[feed])
        running = (conn["start_date"], json.dumps(conn["config"], sort_keys=True, default=str))
        if feed in self._workers and self._running.get(feed) == running:
            return
        await self._stop_feed(feed)
        await self._start_worker(feed, conn)
        self._running[feed] = running

    async def _stop_feed(self, feed: tuple) -> None:
        self._running.pop(feed, None)
        worker = self._workers.pop(feed, None)
        if worker:
            await worker.stop()
        task = self._worker_tasks.pop(feed, None)
        if task and not task.done():
            task.cancel()

    async def _start_worker(self, feed: tuple, conn: dict) -> None:
        name = conn["name"]
        code = conn.pop("_code")
        try:
            config = connection_config(conn)
            # The connection's start date is the source's to read too, so it can fetch the
            # history the collector will ask for in parts at once.
            if conn.get("start_date"):
                config = {**config, "start_date": conn["start_date"]}
            source = ScriptSource(code=code, config=config)

            agg_script = None
            agg_name = conn.get("aggregation", "").strip()
            if agg_name:
                agg_code = await self._db.get_plugin_code(
                    conn.get("project", "default"), "aggregation", agg_name
                )
                if not agg_code:
                    from tradingkit.core.plugin_registry import get_builtin_registry
                    _BUILTINS = get_builtin_registry("TRADINGKIT_AGGREGATIONS_MODULE", "BUILTIN_AGGREGATIONS")
                    agg_code = _BUILTINS.get(agg_name)
                if agg_code:
                    from tradingkit.aggregation import AggregationScript
                    agg_script = AggregationScript(agg_code)
                else:
                    logger.warning(f"Aggregation script not found: {agg_name!r}")

            worker = _ConnectionWorker(
                conn, self._db, source, self._live_feed, agg_script, **self._timing
            )
            self._workers[feed] = worker
            self._worker_tasks[feed] = asyncio.create_task(worker.run(), name=f"worker-{name}")
            logger.info(f"DataCollector: started worker for {name} ({conn['symbol']} {conn['timeframe']})")
        except Exception as e:
            logger.error(f"DataCollector: failed to start {name}: {e}")


__all__ = ["ConnectionStorage", "DataCollector", "connection_config", "connection_storage", "set_feed_exchange"]
