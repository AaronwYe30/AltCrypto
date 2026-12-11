"""Download / top up the data for ETH, SOL, XRP, DOGE and HYPE (read-only API calls, no orders).

Per coin, into data/<COIN>/:
  markets.jsonl          every settled Kalshi 15-minute market (archived + live)
  candles/YYYY-MM.jsonl  Kalshi's 1-minute YES bid/ask for minutes 0-10 of each window
  index/YYYY-MM-DD.csv.gz the coin's 1-second CF Benchmarks index (time_ms,value)
  done/YYYY-MM           marker: nothing left to fetch for that month
Resumable: Ctrl-C any time and run it again. Archived markets need one request each (Kalshi has no batch for them).
Speed: RATE read tokens/s (default 100 of the Basic tier's 200, so anything else on the same Kalshi account keeps
headroom); Kalshi answers some requests with 429 and the script slows down by itself.
BACKFILL=1 also fetches each coin's index from Nov 1 2025 up to its first Kalshi market (for v4's early months).

    caffeinate -i python download.py            COINS=XRP,DOGE ...    RATE=150 ...    BACKFILL=1 ...
"""
import csv
import gzip
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta

import common as C

NOT_FOUND, get = C.NOT_FOUND, C.get
KEEP = ("ticker", "open_time", "close_time", "floor_strike", "result", "expiration_value", "status", "settlement_ts",
        "volume_fp", "volume")
FIRST_MONTH = "2025-12"


def cdir(coin, *p):
    return os.path.join(C.DATA, coin, *p)


def list_markets(coin):
    """Every settled market of the series, merged into data/<COIN>/markets.jsonl. Returns (markets, complete)."""
    series = C.SERIES[coin][0]
    fn = cdir(coin, "markets.jsonl")
    rows, ok = {}, True
    if os.path.exists(fn):
        for line in open(fn):
            r = json.loads(line)
            rows[r["ticker"]] = r
    for path, extra in (("/historical/markets", {}), ("/markets", {"status": "settled"})):
        cursor = ""
        for _ in range(300):
            d = get(path, dict({"series_ticker": series, "limit": 1000, "cursor": cursor}, **extra))
            if d is None:
                ok = False
            if d is None or d is NOT_FOUND:
                break
            ms = d.get("markets") or []
            for m in ms:
                if m.get("result") in ("yes", "no") and m.get("open_time"):
                    rows[m["ticker"]] = {k: m.get(k) for k in KEEP}
            cursor = d.get("cursor") or ""
            if not cursor or not ms:
                break
    out = sorted(rows.values(), key=lambda r: r["open_time"])
    os.makedirs(cdir(coin), exist_ok=True)
    with open(fn + ".tmp", "w") as fh:
        for r in out:
            fh.write(json.dumps(r) + "\n")
    os.replace(fn + ".tmp", fn)
    return out, ok


def trim(cs, o):
    return [c for c in cs if o < int(c["end_period_ts"]) <= o + 600]


def candles_one(series, m, archived):
    o = C.ts(m["open_time"])
    p = {"start_ts": o, "end_ts": o + 600, "period_interval": 1}
    paths = [f"/historical/markets/{m['ticker']}/candlesticks", f"/series/{series}/markets/{m['ticker']}/candlesticks"]
    if not archived:
        paths.reverse()
    for k, path in enumerate(paths):
        d = get(path, p)
        if d is None:
            return None
        if d is NOT_FOUND:
            continue
        cs = trim(d.get("candlesticks") or [], o)
        if cs or k == len(paths) - 1:
            return [{"ticker": m["ticker"], "candlesticks": cs}]
    return [{"ticker": m["ticker"], "candlesticks": []}]


def candles_batch(series, ms):
    o0, o1 = C.ts(ms[0]["open_time"]), C.ts(ms[-1]["open_time"])
    d = get("/markets/candlesticks", {"market_tickers": ",".join(m["ticker"] for m in ms), "start_ts": o0,
                                      "end_ts": o1 + 600, "period_interval": 1})
    got = {} if (d is None or d is NOT_FOUND) else {x.get("market_ticker"): x.get("candlesticks") or []
                                                      for x in d.get("markets") or []}
    out = []
    for m in ms:
        cs = trim(got.get(m["ticker"]) or [], C.ts(m["open_time"]))
        if cs:
            out.append({"ticker": m["ticker"], "candlesticks": cs})
        else:
            r = candles_one(series, m, True)
            if r is None:
                return None
            out += r
    return out


def batches(ms):
    """Consecutive live markets, as many per request as Kalshi's 10,000-candle limit allows (~25)."""
    out, cur = [], []
    for m in ms:
        trial = cur + [m]
        span = (C.ts(trial[-1]["open_time"]) + 600 - C.ts(trial[0]["open_time"])) // 60
        if cur and (len(trial) * span > 9_900 or len(trial) > 100):
            out.append(cur)
            trial = [m]
        cur = trial
    return out + ([cur] if cur else [])


def iso(t):
    return t.strftime("%Y-%m-%dT%H:00:00.000Z")


def whole_seconds(d, lo, hi):
    return [(int(p["time"]), p["value"]) for p in ((d or {}).get("data") or {}).get("payload") or []
            if int(p["time"]) % 1000 == 0 and lo <= int(p["time"]) < hi]


def index_mode(idx):
    """'DAY' if one request returns a whole day of 1-second values (24x fewer requests), else 'HOUR'."""
    day = (datetime.now(C.UTC) - timedelta(days=2)).replace(hour=0, minute=0, second=0, microsecond=0)
    t0 = int(day.timestamp() * 1000)
    d = get("/cfbenchmarks/history/values", {"id": idx, "timespan": "DAY", "timestamp": iso(day)}, auth=True, cost=50,
            quiet=True)
    n = len({t for t, _ in whole_seconds(d if d is not NOT_FOUND else None, t0, t0 + 86_400_000)})
    return "DAY" if n >= 80_000 else "HOUR"


def fetch_index_day(idx, day, fn, mode):
    t0 = int(day.timestamp() * 1000)
    spans = [(day, "DAY")] if mode == "DAY" else [(day + timedelta(hours=h), "HOUR") for h in range(24)]
    pts = []
    for start, span in spans:
        if start > datetime.now(C.UTC):
            break
        d = get("/cfbenchmarks/history/values", {"id": idx, "timespan": span, "timestamp": iso(start)}, auth=True,
                cost=50)
        if d is None:
            return None
        if d is not NOT_FOUND:
            pts += whole_seconds(d, t0, t0 + 86_400_000)
    with gzip.open(fn + ".tmp", "wt", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["time_ms", "value"])
        w.writerows(sorted(set(pts)))
    os.replace(fn + ".tmp", fn)
    return True


def have_candles(coin):
    have = set()
    d = cdir(coin, "candles")
    for f in (os.listdir(d) if os.path.isdir(d) else []):
        for line in open(os.path.join(d, f)):
            have.add(json.loads(line)["ticker"])
    return have


def need_key():
    C.API["signer"], msg = C.signer_from_config()
    print(f"Kalshi key: {msg}   read budget used: {C.RATE:.0f} tokens/s", flush=True)
    if C.API["signer"] is None:
        sys.exit("The index history needs the prod key (read-only). Put KALSHI_PROD_KEY_ID and "
                 "KALSHI_PROD_PRIVATE_KEY_PATH in AltCrypto/.env and re-run.")


def download(coins):
    need_key()
    cut = C.parse_iso((get("/historical/cutoff", {}) or {}).get("market_settled_ts"))
    print(f"Kalshi archive cutoff: {datetime.fromtimestamp(cut, C.ET):%Y-%m-%d %H:%M} ET" if cut else
          "Kalshi archive cutoff: unknown (will try both endpoints)")
    plan, listed_ok = [], {}
    for coin in coins:
        series, idx = C.SERIES[coin]
        ms, listed_ok[coin] = list_markets(coin)
        ms = [m for m in ms if C.month_of(C.ts(m["open_time"])) >= FIRST_MONTH]
        if not ms:
            print(f"  {coin}: no settled markets found")
            continue
        mode = index_mode(idx)
        have = have_candles(coin)
        todo = [m for m in ms if m["ticker"] not in have]
        print(f"  {coin}: {len(ms):,} markets from {ms[0]['open_time'][:10]}, {len(todo):,} still need prices; "
              f"index by {mode}", flush=True)
        by_m = defaultdict(list)
        for m in todo:
            by_m[C.month_of(C.ts(m["open_time"]))].append(m)
        for mo, mm in by_m.items():
            arch = [m for m in mm if cut and C.ts(m["close_time"]) + 3600 < cut]
            live = [m for m in mm if not (cut and C.ts(m["close_time"]) + 3600 < cut)]
            plan += [(mo, coin, "one", (series, m), 10) for m in arch]
            plan += [(mo, coin, "batch", (series, g), 10) for g in batches(live)]
        os.makedirs(cdir(coin, "index"), exist_ok=True)
        day = datetime.fromtimestamp(C.ts(ms[0]["open_time"]) - 7200, C.UTC).replace(hour=0, minute=0, second=0)
        while day <= datetime.now(C.UTC):
            fn = cdir(coin, "index", f"{day:%Y-%m-%d}.csv.gz")
            if not C.index_day_final(fn, day):
                plan.append((C.month_of(int((day + timedelta(hours=12)).timestamp())), coin, "index",
                             (idx, day, fn, mode), 50 if mode == "DAY" else 1200))
            day += timedelta(days=1)
    plan.sort(key=lambda x: (x[0], -coins.index(x[1])), reverse=True)      # newest months first, all coins
    touched = {(c, mo) for mo, c, *_ in plan}
    total_tok = sum(x[4] for x in plan)
    print(f"  {len(plan):,} downloads, at least {total_tok / C.RATE / 3600:.1f} hours at {C.RATE:.0f} tokens/s",
          flush=True)
    fails, handles = defaultdict(int), {}
    runs = {"one": lambda a: candles_one(a[0], a[1], True), "batch": lambda a: candles_batch(*a),
            "index": lambda a: fetch_index_day(*a)}
    t0, done_tok, last = time.time(), 0, 0.0
    pool = ThreadPoolExecutor(12)
    try:
        futs = {pool.submit(runs[k], a): (mo, c, k, tok) for mo, c, k, a, tok in plan}
        for n, fut in enumerate(as_completed(futs), 1):
            mo, c, k, tok = futs[fut]
            done_tok += tok
            try:
                res = fut.result()
            except Exception as e:
                C.FAILED.append(f"{e.__class__.__name__}: {e}")
                res = None
            if res is None:
                fails[(c, mo)] += 1
            elif k != "index":
                if (c, mo) not in handles:
                    os.makedirs(cdir(c, "candles"), exist_ok=True)
                    handles[(c, mo)] = open(cdir(c, "candles", f"{mo}.jsonl"), "a")
                for r in res:
                    handles[(c, mo)].write(json.dumps(r) + "\n")
            if time.time() - last > 60 or n == len(futs):
                last = time.time()
                eta = (total_tok - done_tok) / max(done_tok / max(time.time() - t0, 1), 1e-9) / 3600
                print(f"    {n:,}/{len(futs):,}  ({100 * done_tok / max(total_tok, 1):.0f}%)  working on {mo}  "
                      f"~{eta:.1f} h left  429s: {C.STATS['429']}  failed: {sum(fails.values())}", flush=True)
    except KeyboardInterrupt:
        pool.shutdown(wait=False, cancel_futures=True)
        for h in handles.values():
            h.close()
        sys.exit("\nStopped. Everything downloaded so far is saved - run it again to continue.")
    pool.shutdown(wait=True)
    for h in handles.values():
        h.close()
    for coin in coins:          # a month is complete when nothing in it is left to fetch (marker time = data changed)
        mfile = cdir(coin, "markets.jsonl")
        if not os.path.exists(mfile) or not listed_ok.get(coin):
            continue
        os.makedirs(cdir(coin, "done"), exist_ok=True)
        for mo in {C.month_of(C.ts(json.loads(l)["open_time"])) for l in open(mfile)}:
            marker = cdir(coin, "done", mo)
            if mo >= FIRST_MONTH and not fails[(coin, mo)] and (not os.path.exists(marker) or (coin, mo) in touched):
                open(marker, "w").write(datetime.now(C.ET).isoformat())
    if C.FAILED:
        print(f"  {len(C.FAILED)} downloads failed (first: {C.FAILED[0]}); run it again to fill them in.")


def backfill(coins):
    """Each coin's 1-second index from Nov 1 2025 up to its first Kalshi market (resumable)."""
    if C.API["signer"] is None:
        need_key()
    tasks = []
    with ThreadPoolExecutor(6) as pool:
        for coin in coins:
            mfile = cdir(coin, "markets.jsonl")
            if not os.path.exists(mfile):
                continue
            first = min(C.ts(json.loads(l)["open_time"]) for l in open(mfile))
            idx = C.SERIES[coin][1]
            mode = index_mode(idx)
            os.makedirs(cdir(coin, "index"), exist_ok=True)
            day = (C.V4_FROM.astimezone(C.UTC) - timedelta(days=1)).replace(hour=0, minute=0, second=0)
            n = 0
            while day.timestamp() < first:
                fn = cdir(coin, "index", f"{day:%Y-%m-%d}.csv.gz")
                if not C.index_day_final(fn, day):
                    tasks.append(pool.submit(fetch_index_day, idx, day, fn, mode))
                    n += 1
                day += timedelta(days=1)
            print(f"  {coin}: {n} days of index to fetch before its first market ({mode})", flush=True)
        for k, f in enumerate(as_completed(tasks), 1):
            if f.result() is None:
                C.FAILED.append("index day")
            if k % 20 == 0 or k == len(tasks):
                print(f"    {k}/{len(tasks)} days", flush=True)


if __name__ == "__main__":
    coins = C.coins_from_env()
    download(coins)
    if os.environ.get("BACKFILL") == "1":
        backfill(coins)
