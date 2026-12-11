"""Alt-coin plan, step 5 (EXPLORATORY): v4 + the Kelly switch on Kalshi's 15-min ETH, SOL, XRP, DOGE and HYPE markets
over their WHOLE history (each series' first market -> now), with BTC as the benchmark.  Places no orders.

Why not 18 months: P&L needs Kalshi's own prices, and Kalshi's 15-minute crypto markets only start on 2025-12-10
(BTC; the alt series may be newer). Before that there is only the index - nothing to bet against.

Two versions of v4, both used unchanged on every coin (each coin's price rescaled to BTC size month by month, as in a03):
  walk-forward  THE HONEST NUMBER. A window in month M is scored by v4 retrained on BTC windows before month M only
                (research/alts/v4_walkforward.json from a04 - r31's method). No model has seen the month it scores.
  v4 file       the model the bot runs (direction_model_v4.json), trained on BTC Nov 2025 - Oct 2026 - the same months
                as most of this history: in-sample for BTC, and likely flattering for coins that move with BTC.
Rules: the bot as it runs now (r32/a03): 50/50 blend with Kalshi's mid, 2c minimum edge after fee + 1c slippage,
$12 rule (same % of price on every coin), one bet per window, max 10% of cash, Kelly switch + 14-day losing brake.
$100 fresh at the start of every month (like r38), so months add up and one bad month can't sink the rest.
BTC comes from research/history/dataset25_from2025-11_to2026-12.npz (local; ends when that file was built).

Download (resumable - run it overnight): per coin, every settled market; Kalshi's 1-minute prices for minutes 0-10 of
each window; the 1-second CF Benchmarks index. Kalshi serves archived markets' prices one market per request, so this
is roughly 35,000 requests per coin plus the index. Speed is capped at RATE read tokens/s (default 150 of the Basic
tier's 200 - the bot gets its prices over the WebSocket, so it needs little REST budget). Expect several hours and
about 1 GB in research/alts/history/. Ctrl-C any time and re-run: it picks up where it left off.
    caffeinate -i python research/alts/a05_sim_history.py
    NO_DOWNLOAD=1 python research/alts/a05_sim_history.py   (results from what's downloaded so far; complete months)
    COINS=ETH,HYPE ...  (only some coins)          RATE=100 ...  (gentler on the API)
Writes research/alts/sim_history_report.txt and sim_history_monthly.csv.
"""
import csv
import gzip
import json
import math
import os
import pickle
import re
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import a03_sim_week as a3  # noqa: E402   (imports the bot module too)

bot, ET, UTC, CPS, M4 = a3.bot, a3.ET, a3.UTC, a3.CPS, a3.M4
RESEARCH, CACHE = a3.RESEARCH, a3.CACHE
WF = json.load(open(os.path.join(HERE, "v4_walkforward.json")))
ALTS = [c for c in a3.SERIES if c != "BTC"]
COINS = [c for c in ALTS if c in os.environ.get("COINS", ",".join(ALTS)).split(",")]
RATE = float(os.environ.get("RATE", "150"))
FIRST_MONTH = "2025-12"
NPZ = os.path.join(RESEARCH, "history", "dataset25_from2025-11_to2026-12.npz")
REC_VERSION = 1


def parse_iso(s):
    m = re.match(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)", s or "")
    return int(datetime.fromisoformat(m.group(1) + "+00:00").timestamp()) if m else None


def month_of(o):
    return datetime.fromtimestamp(o, ET).strftime("%Y-%m")


def month_bounds(mo):
    y, m = map(int, mo.split("-"))
    return datetime(y, m, 1, tzinfo=ET), datetime(y + (m == 12), 1 if m == 12 else m + 1, 1, tzinfo=ET)


# =============================================================================================== download
class Tokens:
    """Shared read-token budget (Kalshi: most reads 10 tokens, the CF Benchmarks passthrough 50)."""

    def __init__(self, rate):
        self.rate, self.lock, self.next = rate, threading.Lock(), 0.0

    def wait(self, cost):
        with self.lock:
            now = time.time()
            t = max(now, self.next)
            self.next = t + cost / self.rate
        if t > now:
            time.sleep(t - now)


BUCKET = Tokens(RATE)
FAILED, STATS, _http = [], defaultdict(int), threading.local()
NOT_FOUND = {"_404": True}
signer = None


def get(path, params, auth=False, cost=10, quiet=False):
    """JSON on 200, NOT_FOUND on 404, None on any other failure (the item is retried on the next run)."""
    import requests
    if not hasattr(_http, "s"):
        _http.s = requests.Session()
    for attempt in range(8):
        BUCKET.wait(cost)
        h = signer.headers("GET", a3.PREFIX + path) if auth else {}
        try:
            r = _http.s.get(a3.BASE + path, params=params, headers=h, timeout=60)
        except Exception:
            time.sleep(2 * (attempt + 1))
            continue
        if r.status_code == 429:
            STATS["429"] += 1
            BUCKET.wait(cost * 10)                  # slow everyone down a little
            time.sleep(1 + attempt)
            continue
        if r.status_code >= 500:
            time.sleep(2 * (attempt + 1))
            continue
        if r.status_code == 404:
            return NOT_FOUND
        if r.status_code >= 400:
            if not quiet:
                FAILED.append(f"HTTP {r.status_code} {path}: {r.text[:120]}")
            return None
        return r.json() if r.text else {}
    if not quiet:
        FAILED.append(f"gave up on {path}")
    return None


KEEP = ("ticker", "open_time", "close_time", "floor_strike", "result", "expiration_value", "status", "settlement_ts",
        "volume_fp", "volume")


def list_markets(coin):
    """Every settled market of the series (archived + live), merged into the cache. Returns (markets, complete)."""
    series = a3.SERIES[coin][0]
    fn = os.path.join(CACHE, coin, "markets.jsonl")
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
    os.makedirs(os.path.join(CACHE, coin), exist_ok=True)
    with open(fn + ".tmp", "w") as fh:
        for r in out:
            fh.write(json.dumps(r) + "\n")
    os.replace(fn + ".tmp", fn)
    return out, ok


def trim(cs, o):
    return [c for c in cs if o < int(c["end_period_ts"]) <= o + 600]


def candles_one(series, m, archived):
    o = a3.ts(m["open_time"])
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
    o0, o1 = a3.ts(ms[0]["open_time"]), a3.ts(ms[-1]["open_time"])
    d = get("/markets/candlesticks", {"market_tickers": ",".join(m["ticker"] for m in ms), "start_ts": o0,
                                      "end_ts": o1 + 600, "period_interval": 1})
    got = {} if (d is None or d is NOT_FOUND) else {x.get("market_ticker"): x.get("candlesticks") or []
                                                      for x in d.get("markets") or []}
    out = []
    for m in ms:
        cs = trim(got.get(m["ticker"]) or [], a3.ts(m["open_time"]))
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
        span = (a3.ts(trial[-1]["open_time"]) + 600 - a3.ts(trial[0]["open_time"])) // 60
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
    day = (datetime.now(UTC) - timedelta(days=2)).replace(hour=0, minute=0, second=0, microsecond=0)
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
        if start > datetime.now(UTC):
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
    paths = [os.path.join(CACHE, coin, "candles.jsonl")]
    cdir = os.path.join(CACHE, coin, "candles")
    if os.path.isdir(cdir):
        paths += [os.path.join(cdir, f) for f in os.listdir(cdir)]
    for fn in paths:
        if os.path.exists(fn):
            for line in open(fn):
                have.add(json.loads(line)["ticker"])
    return have


def download():
    global signer
    from kalshi_live import signer_from_config
    signer, msg = signer_from_config(a3.ROOT)
    print(f"Kalshi key: {msg}   read budget used: {RATE:.0f} tokens/s")
    if signer is None:
        sys.exit("The index history needs the prod key (read-only). Add it to .env and re-run.")
    cut = parse_iso((get("/historical/cutoff", {}) or {}).get("market_settled_ts"))
    print(f"Kalshi archive cutoff: {datetime.fromtimestamp(cut, ET):%Y-%m-%d %H:%M} ET" if cut else
          "Kalshi archive cutoff: unknown (will try both endpoints)")
    plan, listed_ok = [], {}                    # plan: (month, coin, kind, payload, tokens)
    for coin in COINS:
        series, idx = a3.SERIES[coin]
        ms, listed_ok[coin] = list_markets(coin)
        ms = [m for m in ms if month_of(a3.ts(m["open_time"])) >= FIRST_MONTH]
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
            by_m[month_of(a3.ts(m["open_time"]))].append(m)
        for mo, mm in by_m.items():
            arch = [m for m in mm if cut and a3.ts(m["close_time"]) + 3600 < cut]
            live = [m for m in mm if not (cut and a3.ts(m["close_time"]) + 3600 < cut)]
            plan += [(mo, coin, "one", (series, m), 10) for m in arch]
            plan += [(mo, coin, "batch", (series, g), 10) for g in batches(live)]
        os.makedirs(os.path.join(CACHE, coin, "index"), exist_ok=True)
        day = (datetime.fromtimestamp(a3.ts(ms[0]["open_time"]) - 7200, UTC)).replace(hour=0, minute=0, second=0)
        while day <= datetime.now(UTC):
            fn = os.path.join(CACHE, coin, "index", f"{day:%Y-%m-%d}.csv.gz")
            if not a3.index_day_final(fn, day):
                plan.append((month_of(int((day + timedelta(hours=12)).timestamp())), coin, "index",
                             (idx, day, fn, mode), 50 if mode == "DAY" else 1200))
            day += timedelta(days=1)
    plan.sort(key=lambda x: (x[0], -COINS.index(x[1])), reverse=True)      # newest months first, all coins
    touched = {(c, mo) for mo, c, *_ in plan}
    total_tok = sum(x[4] for x in plan)
    print(f"  {len(plan):,} downloads, about {total_tok / RATE / 3600:.1f} hours at {RATE:.0f} tokens/s", flush=True)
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
                FAILED.append(f"{e.__class__.__name__}: {e}")
                res = None
            if res is None:
                fails[(c, mo)] += 1
            elif k != "index":
                key = (c, mo)
                if key not in handles:
                    os.makedirs(os.path.join(CACHE, c, "candles"), exist_ok=True)
                    handles[key] = open(os.path.join(CACHE, c, "candles", f"{mo}.jsonl"), "a")
                for r in res:
                    handles[key].write(json.dumps(r) + "\n")
            if time.time() - last > 60 or n == len(futs):
                last = time.time()
                el = time.time() - t0
                eta = (total_tok - done_tok) / max(done_tok / max(el, 1), 1e-9) / 3600
                print(f"    {n:,}/{len(futs):,}  ({100 * done_tok / max(total_tok, 1):.0f}%)  working on {mo}  "
                      f"~{eta:.1f} h left  429s: {STATS['429']}  failed: {sum(fails.values())}", flush=True)
    except KeyboardInterrupt:
        pool.shutdown(wait=False, cancel_futures=True)
        for h in handles.values():
            h.close()
        sys.exit("\nStopped. Everything downloaded so far is saved - re-run the same command to continue.")
    pool.shutdown(wait=True)
    for h in handles.values():
        h.close()
    for coin in COINS:      # a month is complete when nothing in it is left to fetch (marker time = data changed)
        mfile = os.path.join(CACHE, coin, "markets.jsonl")
        if not os.path.exists(mfile) or not listed_ok.get(coin):
            continue
        mdir = os.path.join(CACHE, coin, "done")
        os.makedirs(mdir, exist_ok=True)
        months = {month_of(a3.ts(json.loads(l)["open_time"])) for l in open(mfile)}
        for mo in months:
            marker = os.path.join(mdir, mo)
            if mo >= FIRST_MONTH and not fails[(coin, mo)] and (not os.path.exists(marker) or (coin, mo) in touched):
                open(marker, "w").write(datetime.now(ET).isoformat())
    if FAILED:
        print(f"  {len(FAILED)} downloads failed (first: {FAILED[0]}); re-run to fill them in.")


# =============================================================================================== records
WFA = {m: {cp: (np.array(v[str(cp)]["mu"]), np.array(v[str(cp)]["sd"]), np.array(v[str(cp)]["w"])) for cp in CPS}
       for m, v in WF["months"].items()}


def wf_key(mo):
    keys = sorted(WFA)
    return mo if mo in WFA else (max([k for k in keys if k <= mo]) if mo >= keys[0] else keys[0])


def wf_p(mo, cp, F):
    mu, sd, w = WFA[wf_key(mo)][cp]
    z = w[0] + float(((np.asarray(F) - mu) / sd) @ w[1:])
    return 1 / (1 + math.exp(-max(-30, min(30, z))))


def btc_monthly_median():
    d = np.load(NPZ)
    S = d["E"][:, 2, list(d["EXTRA"]).index("S")]
    mo = np.array([month_of(int(o)) for o in d["OPEN"]])
    return {m: float(np.nanmedian(S[mo == m])) for m in sorted(set(mo)) if np.isfinite(S[mo == m]).any()}


BTC_MED = btc_monthly_median()


def build_month(coin, mo, by_open, Q):
    ms, me = month_bounds(mo)
    d0 = (ms.astimezone(UTC) - timedelta(days=1)).replace(hour=0, minute=0, second=0)
    d1 = (me.astimezone(UTC) + timedelta(days=1)).replace(hour=0, minute=0, second=0)
    ix = a3.Index([os.path.join(CACHE, coin, "index")], d0, d1)
    lo, hi = int(ms.timestamp()), min(int(me.timestamp()), int(time.time()) // 900 * 900)
    med = ix.median(lo, hi)
    stats = dict(markets=0, feats=0, quoted=0, agree=0, n_chk=0, k=math.nan)
    if not np.isfinite(med):
        stats["markets"] = sum(1 for o in by_open if lo <= o < hi)
        return [], stats
    ref = BTC_MED.get(mo) or BTC_MED[max(BTC_MED)]
    ix.scale(ref / med)
    stats["k"] = ix.k
    recs = []
    for o in range(lo, hi, 900):
        m = by_open.get(o)
        if not m:
            continue
        stats["markets"] += 1
        c, y = o + 900, m["result"] == "yes"
        k, s = ix.avg60(o), ix.avg60(c)
        if not (math.isnan(k) or math.isnan(s)):
            stats["n_chk"] += 1
            stats["agree"] += (s > k) == y
        if math.isnan(k):
            continue
        kp = [ix.avg60(o - 900 * j) for j in (1, 2, 3)]
        prev = 0.0 if math.isnan(kp[0]) else (1.0 if k >= kp[0] else -1.0)
        chk = {}
        for cp in CPS:
            r = ix.v4(o + cp, cp, k, c, prev, kp)
            yb, ya = a3.quote(Q, m["ticker"], o, cp)
            chk[cp] = (r[0], yb, ya, r[1], wf_p(mo, cp, r[2])) if r else (math.nan, yb, ya, math.nan, math.nan)
            stats["feats"] += bool(r) and cp == 300
            stats["quoted"] += bool(r) and np.isfinite(yb) and cp == 300
        recs.append({"open": o, "y": y, "k": k, "chk": chk})
    return recs, stats


def coin_records(coin):
    cdir = os.path.join(CACHE, coin)
    mfile, ddir = os.path.join(cdir, "markets.jsonl"), os.path.join(cdir, "done")
    if not os.path.exists(mfile) or not os.path.isdir(ddir):
        return None
    months = sorted(m for m in os.listdir(ddir) if m >= FIRST_MONTH)
    if not months:
        return None
    mk = [json.loads(l) for l in open(mfile)]
    by_open = {a3.ts(m["open_time"]): m for m in mk}
    first = mk[0]["open_time"][:10] if mk else "?"
    Q = None
    recs, stats = [], {}
    os.makedirs(os.path.join(cdir, "records"), exist_ok=True)
    for mo in months:
        pk = os.path.join(cdir, "records", f"{mo}.pkl")
        if os.path.exists(pk) and os.path.getmtime(pk) > os.path.getmtime(os.path.join(ddir, mo)):
            ver, r, st = pickle.load(open(pk, "rb"))
            if ver == REC_VERSION:
                recs += r
                stats[mo] = st
                continue
        if Q is None:
            cfiles = [os.path.join(cdir, "candles.jsonl")]
            if os.path.isdir(os.path.join(cdir, "candles")):
                cfiles += sorted(os.path.join(cdir, "candles", f) for f in os.listdir(os.path.join(cdir, "candles")))
            Q = a3.load_quotes(cfiles)
        r, st = build_month(coin, mo, by_open, Q)
        pickle.dump((REC_VERSION, r, st), open(pk, "wb"))
        recs += r
        stats[mo] = st
        print(f"  {coin} {mo}: {st['markets']:,} windows, {st['quoted']:,} with v4 + Kalshi price at 5:00", flush=True)
    return dict(recs=sorted(recs, key=lambda w: w["open"]), stats=stats, first=first)


def btc_records():
    d = np.load(NPZ)
    X, E, Q, OPEN, Y, K = (d[k] for k in ("X", "E", "Q", "OPEN", "Y", "K"))
    NAMES, EXTRA = list(d["NAMES"]), list(d["EXTRA"])
    ei = {n: i for i, n in enumerate(EXTRA)}
    mo = np.array([month_of(int(o)) for o in OPEN])
    P, PW, F = {}, {}, {}
    for ci, cp in enumerate(CPS):
        x, e = X[:, ci], E[:, ci]
        p1, p2, p3 = e[:, ei["prevz1"]], e[:, ei["prevz2"]], e[:, ei["prevz3"]]
        h = (p1 + p2 + p3) / math.sqrt(3)
        bu, be = (h > .5).astype(float), (h < -.5).astype(float)
        z, so = x[:, NAMES.index("z")], x[:, NAMES.index("since_open")]
        F = np.column_stack([x, p1, p2, p3, e[:, ei["trend30m"]], bu, be, z * bu, z * be, so * bu, so * be])
        m = M4["models"][str(a3.TAU[cp])]
        P[cp] = 1 / (1 + np.exp(-np.clip(m["w"][0] + ((F - m["mu"]) / m["sd"]) @ np.array(m["w"][1:]), -30, 30)))
        PW[cp] = np.full(len(OPEN), np.nan)
        for k in sorted(set(mo)):
            if k < FIRST_MONTH:
                continue
            mu, sd, w = WFA[wf_key(k)][cp]
            sel = mo == k
            PW[cp][sel] = 1 / (1 + np.exp(-np.clip(w[0] + ((F[sel] - mu) / sd) @ w[1:], -30, 30)))
    S = E[:, :, ei["S"]]
    recs, stats = [], defaultdict(lambda: dict(markets=0, feats=0, quoted=0, agree=0, n_chk=0, k=1.0))
    for i in np.where(np.isfinite(Y))[0]:
        if mo[i] < FIRST_MONTH:
            continue
        has_mkt = bool(np.isfinite(Q[i, :, 0]).any())
        stats[mo[i]]["markets"] += has_mkt
        stats[mo[i]]["feats"] += has_mkt and bool(np.isfinite(P[300][i]))
        stats[mo[i]]["quoted"] += has_mkt and bool(np.isfinite(P[300][i]) and np.isfinite(Q[i, 2, 0]))
        recs.append({"open": int(OPEN[i]), "y": bool(Y[i]), "k": K[i],
                     "chk": {cp: (P[cp][i], Q[i, ci, 0], Q[i, ci, 1], S[i, ci], PW[cp][i]) for ci, cp in enumerate(CPS)}})
    end = datetime.fromtimestamp(int(OPEN[np.where(np.isfinite(Y))[0][-1]]), ET)
    return dict(recs=recs, stats=dict(stats), first="2025-12-10", end=end)


# =============================================================================================== simulation
FILE, WALK = 0, 4          # which probability in a check tuple


def simulate(recs, which, monthly=True, guard=False):
    """The bot's rules (r32/a03 simulate) over the whole history. monthly: $100 fresh at each month's start."""
    bank, pending, daily, bets, cur = 100.0, None, defaultdict(float), [], None
    for w in recs:
        o = w["open"]
        t = datetime.fromtimestamp(o, ET)
        day, mo = t.date(), t.strftime("%Y-%m")
        if mo != cur:
            if pending:
                bank += pending[1]
                pending = None
            if monthly:
                bank = 100.0
            cur = mo
        losing = sum(daily[day - timedelta(days=q)] for q in range(1, 15)) < 0
        for cp in CPS:
            if pending and o + cp >= pending[0]:
                bank += pending[1]
                pending = None
            c = w["chk"][cp]
            p, yb, ya, spot = c[which], c[1], c[2], c[3]
            if not np.isfinite(p) or not np.isfinite(yb) or yb <= 0 or ya <= 0 or ya >= 1:
                continue
            gap = spot - w["k"]
            if not np.isfinite(gap) or abs(gap) < bot.NEAR_LINE_USD:
                continue
            mid = (yb + ya) / 2
            if guard and abs(mid - p) > 0.40:
                continue
            frac = (0.5 if cp == 300 else 0.25) * (0.5 if losing else 1)
            b = bot.plan_bet(0.5 * mid + 0.5 * p, ya, round(1 - yb, 4), bank - (pending[2] if pending else 0.0),
                             fraction=frac)
            if not b:
                continue
            won = (b["bet_side"] == "YES") == w["y"]
            per_c = (1 if won else 0) - b["bet_price"] - bot.kalshi_fee(1, b["bet_price"])
            daily[day] += per_c
            pnl = round((b["bet_contracts"] if won else 0) - b["bet_cost"] - b["bet_fee"], 2)
            if pending:
                bank += pending[1]
            pending = (o + 915, pnl, b["bet_cost"] + b["bet_fee"])
            bets.append(dict(month=mo, cp=cp, won=won, pnl=pnl, per_contract=per_c, odd=abs(mid - p) > 0.40))
            break
    if pending:
        bank += pending[1]
    return bank, bets


# =============================================================================================== main
def main():
    if os.environ.get("NO_DOWNLOAD") != "1":
        download()
    data = {"BTC": btc_records()}
    for coin in COINS:
        r = coin_records(coin)
        if r:
            data[coin] = r
        else:
            print(f"  {coin}: no complete months yet")
    res = {}
    for coin, dd in data.items():
        res[coin] = {}
        for label, which in (("walk-forward", WALK), ("v4 file", FILE)):
            _, bets = simulate(dd["recs"], which)
            comp, _ = simulate(dd["recs"], which, monthly=False)
            _, gb = simulate(dd["recs"], which, guard=True)
            res[coin][label] = dict(bets=bets, comp=comp, guard=sum(b["pnl"] for b in gb))

    btc_end = data["BTC"]["end"]
    L = [f"v4 + Kelly switch on every Kalshi 15-min crypto series - exploratory, {datetime.now(ET):%Y-%m-%d %H:%M} ET",
         "Bot rules (r32), $100 fresh each month; alts rescaled to BTC size month by month; Kalshi 1-minute prices.",
         f"BTC from the local dataset (Dec 10 2025 -> {btc_end:%b %d %Y}); alts from each series' first market -> now.",
         ""]
    L.append("Coverage")
    hdr = f"{'coin':5} {'first market':>12} {'months':>6} {'windows':>8} {'v4 ok':>6} {'priced':>6} {'rule ok':>7}"
    L += [hdr, "-" * len(hdr)]
    for coin, dd in data.items():
        st = dd["stats"]
        nm, nf, nq = (sum(s[k] for s in st.values()) for k in ("markets", "feats", "quoted"))
        ag, nc = sum(s["agree"] for s in st.values()), sum(s["n_chk"] for s in st.values())
        rule = f"{100 * ag / nc:.1f}%" if nc else ("n/a" if coin == "BTC" else "?")
        L.append(f"{coin:5} {dd['first']:>12} {len(st):>6} {nm:>8,} {100 * nf / max(nm, 1):>5.0f}% "
                 f"{100 * nq / max(nm, 1):>5.0f}% {rule:>7}")
    L += ["v4 ok = windows with the index data v4 needs; priced = also a two-sided Kalshi quote at 5:00;",
          "rule ok = index-rebuilt result matches Kalshi's official result (checks the index id/data).", ""]
    for label, note in (("walk-forward", "THE HONEST NUMBER - no model saw the month it scores"),
                        ("v4 file", "the file the bot runs; trained on BTC Nov 2025 - Oct 2026 (in-sample for BTC)")):
        L.append(f"{label}: {note}")
        hdr = (f"{'coin':5} {'bets':>6} {'win%':>5} {'1-contract':>10} {'c/bet':>6} {'$ P&L':>9} {'+months':>8} "
               f"{'worst mo':>9} {'best mo':>9} {'compounded':>11} {'odd':>4} {'no-odd $':>9}")
        L += [hdr, "-" * len(hdr)]
        for coin in data:
            r = res[coin][label]
            b = r["bets"]
            pm = defaultdict(float)
            for x in b:
                pm[x["month"]] += x["pnl"]
            flat = sum(x["per_contract"] for x in b)
            L.append(f"{coin:5} {len(b):>6,} {(100 * sum(x['won'] for x in b) / len(b)) if b else 0:>4.0f}% "
                     f"{flat:>+10.2f} {(100 * flat / len(b)) if b else 0:>+5.1f}c {sum(pm.values()):>+9.2f} "
                     f"{sum(v > 0 for v in pm.values()):>3}/{len(pm):<4} {min(pm.values(), default=0):>+9.2f} "
                     f"{max(pm.values(), default=0):>+9.2f} {r['comp']:>11,.2f} {sum(x['odd'] for x in b):>4} "
                     f"{r['guard']:>+9.2f}")
        L.append("")
    L += ["1-contract = P&L if every bet were 1 contract (size-free; compare coins on this and c/bet).",
          "$ P&L = sum of monthly P&L with $100 fresh each month.  compounded = $100 at the start, never reset",
          "(ignores how many contracts Kalshi could actually fill - unrealistic once bets reach thousands of $).",
          "odd = bets where Kalshi's mid was >40 points from v4 (the bot takes them); no-odd $ = $ P&L skipping them.", ""]
    months = sorted({x["month"] for c in res for x in res[c]["walk-forward"]["bets"]})
    L.append("Monthly $ P&L, walk-forward ($100 fresh each month; blank = no data):")
    L.append(f"{'month':8} " + " ".join(f"{c:>8}" for c in data))
    for mo in months:
        row = []
        for c in data:
            st = data[c]["stats"].get(mo)
            v = sum(x["pnl"] for x in res[c]["walk-forward"]["bets"] if x["month"] == mo)
            row.append(f"{v:>+8.2f}" if st and st["quoted"] else f"{'':>8}")
        L.append(f"{mo:8} " + " ".join(row))
    L += ["", "By check, walk-forward, all alts together (1-contract P&L):"]
    for cp in CPS:
        xs = [x for c in res if c != "BTC" for x in res[c]["walk-forward"]["bets"] if x["cp"] == cp]
        if xs:
            L.append(f"  {cp // 60}:{cp % 60:02d}  {len(xs):6,} bets  win {100 * sum(x['won'] for x in xs) / len(xs):3.0f}%  "
                     f"{sum(x['per_contract'] for x in xs):+9.2f}  ({100 * sum(x['per_contract'] for x in xs) / len(xs):+.1f}c/bet)")
    if FAILED:
        L.append(f"\nWARNING: {len(FAILED)} downloads failed (first: {FAILED[0]}). Re-run to fill them in.")
    L.append("\nPaste this whole report back to Claude.")
    out = "\n".join(L)
    print("\n" + out)
    open(os.path.join(HERE, "sim_history_report.txt"), "w").write(out + "\n")
    with open(os.path.join(HERE, "sim_history_monthly.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["coin", "model", "month", "bets", "won", "pnl_usd_100_fresh", "pnl_1_contract"])
        for c in res:
            for label in res[c]:
                pm = defaultdict(list)
                for x in res[c][label]["bets"]:
                    pm[x["month"]].append(x)
                for mo in sorted(pm):
                    xs = pm[mo]
                    wr.writerow([c, label, mo, len(xs), sum(x["won"] for x in xs), round(sum(x["pnl"] for x in xs), 2),
                                 round(sum(x["per_contract"] for x in xs), 2)])


if __name__ == "__main__":
    main()
