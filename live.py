"""Live Kalshi data for one coin over Kalshi's authenticated WebSocket (read-only, never places orders).

Ported from KalshiBot/kalshi_live.py (2026-12-09) and frozen here; only the index id is a parameter:
  * `ticker`              -> live YES bid / ask for the coin's markets the bot tracks
  * `cfbenchmarks_value`  -> the coin's CF Benchmarks index (ETHUSD_RTI, SOLUSD_RTI, ...) about once per second
Subscription rules (from KalshiBot): one subscription per channel per connection; a repeated `subscribe` for a
channel ADDS markets to it; never `unsubscribe`. Reconnects on anything, with backoff.
Also: fetch_index_history() for the startup backfill (REST, signed, read-only).
"""
import asyncio
import json
import random
import threading
import time
from collections import deque
from datetime import datetime, timedelta, timezone

import common as C

WS_URL = "wss://external-api-ws.kalshi.com/trade-api/ws/v2"
WS_PATH = "/trade-api/ws/v2"


def fetch_index_history(signer, index_id, hours=3, log=print):
    """Last `hours` (plus the current partial hour) of whole-second index values: [(second_ms, value)], sorted."""
    import requests
    hour0 = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    pts = {}
    for k in range(hours, -1, -1):
        h = hour0 - timedelta(hours=k)
        path = "/cfbenchmarks/history/values"
        try:
            r = requests.get(C.BASE + path, params={"id": index_id, "timespan": "HOUR",
                                                    "timestamp": h.strftime("%Y-%m-%dT%H:00:00.000Z")},
                             headers=signer.headers("GET", C.PREFIX + path), timeout=15)
            if r.status_code != 200:
                log(f"{index_id} history {h:%H:00}Z: HTTP {r.status_code} (skipped)")
            else:
                for p in ((r.json() or {}).get("data") or {}).get("payload") or []:
                    t = int(p["time"])
                    if t % 1000 == 0:
                        pts[t] = float(p["value"])
        except Exception as e:  # noqa: BLE001
            log(f"{index_id} history {h:%H:00}Z: {type(e).__name__} (skipped)")
        time.sleep(0.5)                        # 50 read tokens per call on the Basic tier
    return sorted(pts.items())


class LiveFeed(threading.Thread):
    """One WebSocket connection in a background thread. Thread-safe reads for the bot:
      quote(ticker) -> (yes_bid, yes_ask, ts_ms) or None;  index_points() -> [(second_ms, value)] (last ~3 h);
      healthy() -> connected and a frame arrived in the last 10 s."""

    def __init__(self, signer, index_id, url=WS_URL, stale_after_s=30.0, log=print, keep_s=3 * 3600):
        super().__init__(daemon=True)
        self.signer, self.index_id, self.url = signer, index_id, url
        self.stale_after_s, self.log = stale_after_s, log
        self.lock = threading.Lock()
        self._quotes, self._tracked, self._added = {}, set(), set()
        self._idx = deque(maxlen=keep_s)
        self._last_frame, self._connected, self._next_id, self._ws = 0.0, False, 1, None
        self.connects, self.errors = 0, []

    # -- API for the bot (any thread)
    def track(self, tickers):
        with self.lock:
            self._tracked.update(tickers)
            if len(self._tracked) > 6:
                self._tracked = set(sorted(self._tracked)[-6:])

    def quote(self, ticker):
        with self.lock:
            return self._quotes.get(ticker)

    def index_points(self):
        with self.lock:
            return list(self._idx)

    def seed(self, points):
        """Merge past (second_ms, value) points into the buffer (live points win). Returns the buffer size."""
        with self.lock:
            merged = {t: v for t, v in points if t % 1000 == 0}
            merged.update(dict(self._idx))
            keep = sorted(merged.items())[-self._idx.maxlen:]
            self._idx.clear()
            self._idx.extend(keep)
            return len(self._idx)

    def healthy(self):
        return self._connected and (time.time() - self._last_frame) < 10

    # -- message handling (pure; tested)
    def handle(self, raw):
        self._last_frame = time.time()
        try:
            m = json.loads(raw)
        except ValueError:
            return
        typ, body = m.get("type"), m.get("msg") or {}
        if typ == "ticker" and body.get("market_ticker"):
            try:
                yb, ya = float(body["yes_bid_dollars"]), float(body["yes_ask_dollars"])
            except (KeyError, TypeError, ValueError):
                return
            with self.lock:
                self._quotes[body["market_ticker"]] = (yb, ya, int(body.get("ts_ms") or time.time() * 1000))
        elif typ == "cfbenchmarks_value" and body.get("index_id") == self.index_id:
            try:
                d = json.loads(body["data"]) if isinstance(body.get("data"), str) else body.get("data") or {}
                t, v = int(d["time"]), float(d["value"])
            except (KeyError, TypeError, ValueError):
                return
            if t % 1000:
                return                          # whole seconds only, as in the training data
            with self.lock:
                if not self._idx or self._idx[-1][0] < t:
                    self._idx.append((t, v))
        elif typ == "error":
            self.errors.append(body)
            self.log(f"Kalshi stream error: {body}")

    # -- connection
    async def _send(self, cmd, params):
        cid = self._next_id
        self._next_id += 1
        await self._ws.send(json.dumps({"id": cid, "cmd": cmd, "params": params}))

    async def _add_new_markets(self):
        with self.lock:
            new = sorted(self._tracked - self._added)
        if new:
            await self._send("subscribe", {"channels": ["ticker"], "market_tickers": new})
            self._added.update(new)

    async def _run(self):
        import websockets
        backoff, reason = 1.0, ""
        while True:
            try:
                async with websockets.connect(self.url, additional_headers=self.signer.headers("GET", WS_PATH),
                                              ping_interval=None, max_size=2**24, max_queue=None,
                                              open_timeout=15) as ws:
                    self._ws, self._added, self._connected = ws, set(), True
                    self.connects += 1
                    self._last_frame = time.time()
                    await self._send("subscribe", {"channels": ["cfbenchmarks_value"], "index_ids": [self.index_id]})
                    await self._add_new_markets()
                    self.log(f"Kalshi live stream: CONNECTED (live Kalshi prices + {self.index_id})")
                    backoff, last = 1.0, time.monotonic()
                    while True:
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=1.0)
                            last = time.monotonic()
                            self.handle(raw if isinstance(raw, str) else raw.decode())
                        except asyncio.TimeoutError:
                            if time.monotonic() - last > self.stale_after_s:
                                raise ConnectionError(f"no frames for {self.stale_after_s:.0f}s")
                        await self._add_new_markets()
            except Exception as e:  # noqa: BLE001
                reason = f"{type(e).__name__}: {str(e)[:200]}"
            finally:
                self._ws, self._connected = None, False
            self.log(f"Kalshi live stream: DISCONNECTED ({reason}); reconnecting in {backoff:.0f}s "
                     "(no paper bets until it's back)")
            await asyncio.sleep(backoff * (0.5 + random.random()))
            backoff = min(30.0, backoff * 2)

    def run(self):
        asyncio.run(self._run())
