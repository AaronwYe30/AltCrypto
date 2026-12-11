"""Alt-coin plan, step 3 (EXPLORATORY): what would v4 + the Kelly switch have made on each Kalshi 15-min crypto
series over the past week?  Read-only: downloads public market data + the signed index history, places no orders.

ZERO-SHOT: the BTC v4 model file (research/direction_model_v4.json) is used unchanged on every coin. Almost all of
v4's inputs are measured in the coin's own volatility (z, r10..r3600, since_open, open_gap, vol_ratio, prevz,
trend30m), so they mean the same thing on any coin. Two inputs are in BTC dollars - `vol` (log of the per-second
dollar volatility) and the +$0.005 tie-break in z - and the bot's $12 near-the-line rule is in BTC dollars too.
So each alt's index is multiplied by one constant (BTC's median price this week / the coin's median price this
week): the model then sees the coin as "BTC with this coin's percentage moves", and the $12 rule becomes the same
% distance it is for BTC. BTC itself runs through the same code as the benchmark.

Rules = r32_sim_week.py (the bot as it runs now): bot.plan_bet with a 50/50 blend of v4 and Kalshi's mid, 2c minimum
edge after fee + 1c slippage, $12 rule, two-sided live quote, one bet per window, max 10% of cash, Kelly switch
(half-Kelly at the 5:00 check, quarter elsewhere, halved while the previous 14 days' per-contract P&L is negative).
$100 fresh per coin. Kalshi prices = 1-minute candlesticks (r32's source; matched the bot's live quotes to ~1c).
The losing brake has no history before the week unless WARM=14 (downloads 14 more days, ~3x as long).

Run on the Mac from the KalshiBot folder, venv active (about 10 minutes; safe to stop and re-run, it resumes;
the bot can keep running - downloads stay at half of Kalshi's rate limit):
    python research/alts/a03_sim_week.py
    DAYS=7 WARM=14 python research/alts/a03_sim_week.py      (with the losing brake warmed up)
Cache: research/alts/history/<COIN>/   Writes research/alts/sim_week_report.txt and sim_week_bets.csv
"""
import csv
import gzip
import json
import math
import os
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESEARCH = os.path.dirname(HERE)
ROOT = os.path.dirname(RESEARCH)
sys.argv = sys.argv[:1]
sys.path.insert(0, ROOT)
import kalshi_btc15_bot as bot  # noqa: E402

ET, UTC = ZoneInfo("America/New_York"), timezone.utc
SERIES = {"BTC": ("KXBTC15M", "BRTI"), "ETH": ("KXETH15M", "ETHUSD_RTI"), "SOL": ("KXSOL15M", "SOLUSD_RTI"),
          "XRP": ("KXXRP15M", "XRPUSD_RTI"), "DOGE": ("KXDOGE15M", "DOGEUSD_RTI"),
          "HYPE": ("KXHYPE15M", "HYPEUSD_RTI")}
DAYS = int(os.environ.get("DAYS", "7"))
WARM = int(os.environ.get("WARM", "0"))
CACHE = os.path.join(HERE, "history")
M4 = json.load(open(os.path.join(RESEARCH, "direction_model_v4.json")))
CPS = (5, 60, 300, 600)
TAU = {5: 900, 60: 840, 300: 600, 600: 300}
BASE, PREFIX = "https://external-api.kalshi.com/trade-api/v2", "/trade-api/v2"


def ts(s):
    return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp())


# =============================================================================================== download
class Limiter:
    def __init__(self, per_sec):
        self.gap, self.lock, self.next = 1.0 / per_sec, threading.Lock(), 0.0

    def wait(self):
        with self.lock:
            now = time.time()
            t = max(now, self.next)
            self.next = t + self.gap
        if t > now:
            time.sleep(t - now)


PUB, SIGNED = Limiter(8), Limiter(2)   # Kalshi basic tier allows 20 reads/s: stay at half so the live bot's own
                                       # calls on the same account never hit a rate limit
FAILED = []
_http = threading.local()
signer = None


def get(path, params, auth=False, lim=PUB):
    import requests
    if not hasattr(_http, "s"):
        _http.s = requests.Session()
    for attempt in range(8):
        lim.wait()
        h = signer.headers("GET", PREFIX + path) if auth else {}
        try:
            r = _http.s.get(BASE + path, params=params, headers=h, timeout=30)
        except Exception:
            time.sleep(2 * (attempt + 1))
            continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2 * (attempt + 1))
            continue
        if r.status_code == 404:
            return None
        if r.status_code >= 400:
            FAILED.append(f"HTTP {r.status_code} {path}")
            return None
        return r.json() if r.text else {}
    FAILED.append(f"gave up {path}")
    return None


def fetch_markets(series, since):
    keep = ("ticker", "open_time", "close_time", "floor_strike", "result", "expiration_value", "status")
    rows, cursor = {}, ""
    for _ in range(40):
        d = get("/markets", {"series_ticker": series, "status": "settled", "min_close_ts": int(since.timestamp()),
                             "limit": 1000, "cursor": cursor}) or {}
        ms = d.get("markets") or []
        for m in ms:
            if m.get("result") in ("yes", "no") and m.get("open_time"):
                rows[m["ticker"]] = {k: m.get(k) for k in keep}
        cursor = d.get("cursor") or ""
        if not cursor or not ms:
            break
    return sorted(rows.values(), key=lambda r: r["open_time"])


def fetch_candles(series, m):
    p = {"start_ts": ts(m["open_time"]), "end_ts": ts(m["close_time"]), "period_interval": 1}
    d = get(f"/series/{series}/markets/{m['ticker']}/candlesticks", p)
    if not d or not d.get("candlesticks"):
        d = get(f"/historical/markets/{m['ticker']}/candlesticks", p) or {}
    return {"ticker": m["ticker"], "candlesticks": d.get("candlesticks") or []}


def index_day_final(fn, day):
    return os.path.exists(fn) and os.path.getmtime(fn) > (day + timedelta(days=1, minutes=30)).timestamp()


def fetch_index_day(idx, day, fn):
    pts = []
    for h in range(24):
        hour = day + timedelta(hours=h)
        if hour > datetime.now(UTC):
            break
        d = get("/cfbenchmarks/history/values", {"id": idx, "timespan": "HOUR",
                                                 "timestamp": hour.strftime("%Y-%m-%dT%H:00:00.000Z")},
                auth=True, lim=SIGNED)
        for p in ((d or {}).get("data") or {}).get("payload") or []:
            t = int(p["time"])
            if t % 1000 == 0:
                pts.append((t, p["value"]))
    tmp = fn + ".tmp"
    with gzip.open(tmp, "wt", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["time_ms", "value"])
        w.writerows(sorted(set(pts)))
    os.replace(tmp, fn)
    return len(pts)


def download(first_open, coins):
    global signer
    from kalshi_live import signer_from_config
    signer, msg = signer_from_config(ROOT)
    print(f"Kalshi key: {msg}")
    if signer is None:
        sys.exit("The index history needs the prod key (read-only). Add it to .env and re-run.")
    day0 = (first_open - timedelta(hours=2)).astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    days = []
    d = day0
    while d <= datetime.now(UTC):
        days.append(d)
        d += timedelta(days=1)
    tasks, markets, handles = [], {}, {}
    with ThreadPoolExecutor(8) as pool:
        for coin in coins:
            series, idx = SERIES[coin]
            os.makedirs(os.path.join(CACHE, coin, "index"), exist_ok=True)
            mk = fetch_markets(series, first_open)
            markets[coin] = mk
            with open(os.path.join(CACHE, coin, "markets.jsonl"), "w") as fh:
                for m in mk:
                    fh.write(json.dumps(m) + "\n")
            cpath = os.path.join(CACHE, coin, "candles.jsonl")
            have = set()
            if os.path.exists(cpath):
                for line in open(cpath):
                    r = json.loads(line)
                    if r.get("candlesticks"):
                        have.add(r["ticker"])
            handles[coin] = open(cpath, "a")
            todo = [m for m in mk if m["ticker"] not in have]
            print(f"  {coin}: {len(mk)} settled markets listed, {len(todo)} need 1-minute prices", flush=True)
            for m in todo:
                tasks.append(pool.submit(lambda s=series, m=m, c=coin: ("c", c, fetch_candles(s, m))))
            for day in days:
                fn = os.path.join(CACHE, coin, "index", f"{day:%Y-%m-%d}.csv.gz")
                if not index_day_final(fn, day):
                    tasks.append(pool.submit(lambda i=idx, d=day, f=fn, c=coin: ("i", c, fetch_index_day(i, d, f))))
        print(f"  downloading {len(tasks)} items ...", flush=True)
        for n, fut in enumerate(as_completed(tasks), 1):
            try:
                kind, coin, res = fut.result()
            except Exception as e:          # one bad item shouldn't stop the run; a re-run fills it in
                FAILED.append(f"{e.__class__.__name__}: {e}")
                continue
            if kind == "c":
                handles[coin].write(json.dumps(res) + "\n")
            if n % 250 == 0 or n == len(tasks):
                print(f"    {n}/{len(tasks)}", flush=True)
    for h in handles.values():
        h.close()
    return markets


# =============================================================================================== features
class Index:
    """1-second index for a span of UTC days, scaled by a constant; same helpers as r26's Chunk."""

    def __init__(self, dirs, d0, d1):
        self.T0 = int(d0.timestamp())
        self.N = int((d1 - d0).total_seconds())
        V = np.full(self.N, np.nan)
        day = d0
        while day < d1:
            for dr in dirs:
                fn = os.path.join(dr, f"{day:%Y-%m-%d}.csv.gz")
                if os.path.exists(fn):
                    with gzip.open(fn, "rt") as f:
                        next(f)
                        a = np.loadtxt(f, delimiter=",", ndmin=2)
                    if len(a):
                        i = (a[:, 0] // 1000).astype(np.int64) - self.T0
                        ok = (i >= 0) & (i < self.N)
                        V[i[ok]] = a[ok, 1]
                    break
            day += timedelta(days=1)
        self.raw = V
        self.scale(1.0)

    def scale(self, k):
        V = self.raw * k
        P = ~np.isnan(V)
        self.k, self.V, self.P = k, V, P
        self.LAST = np.maximum.accumulate(np.where(P, np.arange(self.N, dtype=np.int64), -1))
        D = np.where(P[1:] & P[:-1], V[1:] - V[:-1], 0.0)
        self.CN = np.concatenate([[0], np.cumsum(P[1:] & P[:-1], dtype=np.int64)])
        self.C1 = np.concatenate([[0.0], np.cumsum(D)])
        self.C2 = np.concatenate([[0.0], np.cumsum(D * D)])
        self.S1 = np.concatenate([[0.0], np.cumsum(np.where(P, V, 0.0))])
        self.SN = np.concatenate([[0], np.cumsum(P, dtype=np.int64)])

    def median(self, t0, t1):
        a, b = max(t0 - self.T0, 0), min(t1 - self.T0, self.N)
        return float(np.nanmedian(self.raw[a:b]))

    def val(self, t):
        i = t - self.T0
        if i < 0 or i >= self.N:
            return math.nan
        j = self.LAST[i]
        return self.V[j] if j >= 0 else math.nan

    def avg60(self, t_end):
        a, b = t_end - 60 - self.T0, t_end - self.T0
        if a < 0 or b > self.N:
            return math.nan
        n = self.SN[b] - self.SN[a]
        return (self.S1[b] - self.S1[a]) / n if n >= 30 else math.nan

    def sig(self, t, w):
        a, b = t - w - self.T0, t - self.T0
        if a < 0 or b > self.N:
            return None, 0
        n = int(self.CN[b] - self.CN[a])
        if n < 2:
            return None, 0
        s1, s2 = self.C1[b] - self.C1[a], self.C2[b] - self.C2[a]
        return math.sqrt(max((s2 - s1 * s1 / n) / (n - 1), 1e-6)), n

    def v4(self, t, cp, strike, close, prev, k_prev):
        """v4's P(Over) at time t (same inputs as r26 feats + r32 v4()), and the index value used."""
        i = t - self.T0
        if i < 3600 or i >= self.N:
            return None
        j = int(self.LAST[i])
        if j < 0:
            return None
        now = j + self.T0
        secs_left = close - now
        if secs_left <= 60:
            return None
        tau_m = min(M4["taus"], key=lambda x: abs(x - secs_left))
        S = self.V[j]
        s15, n15 = self.sig(now, 900)
        s60, _ = self.sig(now, 3600)
        if s15 is None or n15 < 540 or s60 is None:
            return None
        val = self.val
        f = {"z": max(-8, min(8, (S - strike + 0.005) / (s15 * math.sqrt(secs_left - 40))))}
        for h in (10, 30, 60, 300, 900, 3600):
            f[f"r{h}"] = max(-6, min(6, (S - val(now - h)) / (s15 * math.sqrt(h))))
        So = val(close - 900)
        f["since_open"] = 0.0 if tau_m == 900 else max(-6, min(6, (S - So) / (s15 * math.sqrt(max(900 - secs_left, 1)))))
        f["open_gap"] = max(-6, min(6, (So - strike) / (s15 * math.sqrt(860))))
        f["vol_ratio"] = math.log(s15 / s60)
        f["vol"] = math.log(s15)
        hr = (now * 1000 // 3_600_000) % 24
        f["hs"], f["hc"], f["prev"] = math.sin(2 * math.pi * hr / 24), math.cos(2 * math.pi * hr / 24), prev
        k = [strike] + k_prev
        zz = [max(-6, min(6, (k[q] - k[q + 1]) / (s15 * 30))) if not math.isnan(k[q + 1]) else 0.0 for q in range(3)]
        f["prevz1"], f["prevz2"], f["prevz3"] = zz
        f["trend30m"] = max(-6, min(6, (S - val(now - 1800)) / (s15 * math.sqrt(1800))))
        if any(math.isnan(x) for x in f.values()):
            return None
        h3 = (zz[0] + zz[1] + zz[2]) / math.sqrt(3)
        bu, be = float(h3 > .5), float(h3 < -.5)
        f.update(h45_bull=bu, h45_bear=be, z_x_bull=f["z"] * bu, z_x_bear=f["z"] * be,
                 since_open_x_bull=f["since_open"] * bu, since_open_x_bear=f["since_open"] * be)
        m = M4["models"][str(TAU[cp])]
        zs = m["w"][0] + sum(m["w"][q + 1] * (f[n] - m["mu"][q]) / m["sd"][q] for q, n in enumerate(M4["names"]))
        return 1 / (1 + math.exp(-max(-30, min(30, zs)))), S, [f[n] for n in M4["names"]]


def load_quotes(paths):
    Q = {}
    for fn in paths:
        if not os.path.exists(fn):
            continue
        for line in open(fn):
            r = json.loads(line)
            d = {}
            for c in r.get("candlesticks") or []:
                px = lambda side, k: float(c[side].get(k, c[side].get(k + "_dollars")))  # noqa: E731
                try:
                    d[int(c["end_period_ts"])] = (px("yes_bid", "open"), px("yes_ask", "open"),
                                                  px("yes_bid", "close"), px("yes_ask", "close"))
                except (KeyError, TypeError, ValueError, AttributeError):
                    pass
            if d or r["ticker"] not in Q:
                Q[r["ticker"]] = d
    return Q


def quote(Q, tk, o, cp):
    d = Q.get(tk) or {}
    if cp == 5:
        q = d.get(o + 60)
        return (q[0], q[1]) if q else (math.nan, math.nan)
    ends = [e for e in d if o < e <= o + cp]
    if not ends:
        return (math.nan, math.nan)
    q = d[max(ends)]
    return q[2], q[3]


def windows(ix, markets, Q, first_open, last_open):
    """One record per settled Kalshi window: official result, scaled target, and per check (p, bid, ask, spot)."""
    by_open = {ts(m["open_time"]): m for m in markets}
    out, agree, n_chk = [], 0, 0
    for o in range(first_open, last_open + 1, 900):
        m = by_open.get(o)
        if not m:
            continue
        c = o + 900
        k, s = ix.avg60(o), ix.avg60(c)
        y = m["result"] == "yes"
        if not (math.isnan(k) or math.isnan(s)):
            n_chk += 1
            agree += (s > k) == y
        if math.isnan(k):
            continue
        kp = [ix.avg60(o - 900 * j) for j in (1, 2, 3)]
        prev = 0.0 if math.isnan(kp[0]) else (1.0 if k >= kp[0] else -1.0)
        chk = {}
        for cp in CPS:
            r = ix.v4(o + cp, cp, k, c, prev, kp)
            yb, ya = quote(Q, m["ticker"], o, cp)
            chk[cp] = (r[0] if r else math.nan, yb, ya, r[1] if r else math.nan)
        out.append({"open": o, "y": y, "k": k, "ticker": m["ticker"], "chk": chk})
    return out, agree, n_chk


# =============================================================================================== simulation
def simulate(recs, start, warm):
    """r32_sim_week.run('v4', switch=True) on these records. start/warm are unix seconds (ET midnights)."""
    bank, pending, daily, bets, odd = 100.0, None, defaultdict(float), [], 0
    for w in recs:
        o = w["open"]
        if o < warm:
            continue
        t = datetime.fromtimestamp(o, ET)
        day, counting = t.date(), o >= start
        losing = sum(daily[day - timedelta(days=q)] for q in range(1, 15)) < 0
        for cp in CPS:
            if pending and o + cp >= pending[0]:
                bank += pending[1]
                pending = None
            p, yb, ya, spot = w["chk"][cp]
            if not np.isfinite(p) or not np.isfinite(yb) or yb <= 0 or ya <= 0 or ya >= 1:
                continue
            gap = spot - w["k"]
            if not np.isfinite(gap) or abs(gap) < bot.NEAR_LINE_USD:
                continue
            frac = (0.5 if cp == 300 else 0.25) * (0.5 if losing else 1)
            avail = (bank - (pending[2] if pending else 0.0)) if counting else 100.0
            b = bot.plan_bet(0.5 * (yb + ya) / 2 + 0.5 * p, ya, round(1 - yb, 4), avail, fraction=frac)
            if not b:
                continue
            won = (b["bet_side"] == "YES") == w["y"]
            per_c = (1 if won else 0) - b["bet_price"] - bot.kalshi_fee(1, b["bet_price"])
            daily[day] += per_c
            if counting:
                n = b["bet_contracts"]
                pnl = round((n if won else 0) - b["bet_cost"] - b["bet_fee"], 2)
                odd += abs((yb + ya) / 2 - p) > 0.40
                if pending:
                    bank += pending[1]
                pending = (o + 915, pnl, b["bet_cost"] + b["bet_fee"])
                bets.append(dict(time=t, cp=cp, side=b["bet_side"], n=n, price=b["bet_price"], won=won, pnl=pnl,
                                 frac=frac, p=p, mid=(yb + ya) / 2, per_contract=per_c))
            break
    if pending:
        bank += pending[1]
    return bank, bets, odd


# =============================================================================================== main
def main():
    coins = [c for c in SERIES if c in os.environ.get("COINS", ",".join(SERIES)).split(",")]
    if "BTC" not in coins:
        coins = ["BTC"] + coins
    now_et = datetime.now(ET)
    start = (now_et - timedelta(days=DAYS)).replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
    warm = start - timedelta(days=WARM)
    first_open = warm - timedelta(hours=1)
    print(f"Week sim, zero-shot v4: {start:%a %b %d} 00:00 ET -> now"
          + (f" (brake warm-up from {warm:%b %d})" if WARM else ""), flush=True)
    if os.environ.get("NO_DOWNLOAD") != "1":
        download(first_open, coins)
    d0 = (first_open - timedelta(hours=2)).astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    d1 = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
    last_open = int(datetime.now(UTC).timestamp()) // 900 * 900 - 900
    s_ts, w_ts = int(start.timestamp()), int(warm.timestamp())
    res, btc_ref = {}, None
    for coin in coins:
        cdir = os.path.join(CACHE, coin)
        if not os.path.exists(os.path.join(cdir, "markets.jsonl")):
            print(f"  {coin}: no data downloaded - skipped", flush=True)
            continue
        ix = Index([os.path.join(cdir, "index")], d0, d1)
        med = ix.median(s_ts, last_open + 900)
        if not np.isfinite(med):
            print(f"  {coin}: no index data for this week - skipped", flush=True)
            continue
        if coin == "BTC":
            btc_ref = med
        if btc_ref is None:
            sys.exit("BTC data is needed as the reference - re-run.")
        ix.scale(btc_ref / med)
        mk = [json.loads(l) for l in open(os.path.join(cdir, "markets.jsonl"))]
        Q = load_quotes([os.path.join(cdir, "candles.jsonl")])
        recs, agree, n_chk = windows(ix, mk, Q, int(first_open.timestamp()) // 900 * 900, last_open)
        bank, bets, odd = simulate(recs, s_ts, w_ts)
        scored = [r for r in recs if r["open"] >= s_ts]
        n_quoted = sum(1 for r in scored for cp in CPS if np.isfinite(r["chk"][cp][0]) and np.isfinite(r["chk"][cp][1]))
        typ = [abs(ix.avg60(r["open"] + 900) - r["k"]) / r["k"] * 100 for r in scored
               if np.isfinite(ix.avg60(r["open"] + 900))]
        res[coin] = dict(bank=bank, bets=bets, odd=odd, windows=len(scored), quoted=n_quoted, agree=agree,
                         n_chk=n_chk, med=med, k=ix.k, move=float(np.median(typ)) if typ else math.nan)
        print(f"  {coin}: {len(scored)} windows, {len(bets)} bets, ends ${bank:,.2f}", flush=True)

    btc_move = res["BTC"]["move"]
    L = [f"v4 + Kelly switch, ZERO-SHOT on each coin - {start:%a %b %d} 00:00 ET -> {datetime.now(ET):%a %b %d %H:%M} ET",
         f"$100 fresh per coin, bot rules (r32), Kalshi 1-minute prices; losing brake "
         + (f"warmed up from {warm:%b %d}" if WARM else "starts with no history (WARM=0)"), ""]
    hdr = (f"{'coin':5} {'windows':>7} {'checks':>6} {'rule ok':>8} {'15m move':>8} {'bets':>4} {'won':>4} {'win%':>5} "
           f"{'end bank':>9} {'P&L':>8} {'1-contract':>10} {'avg px':>6} {'odd':>4}")
    L += [hdr, "-" * len(hdr)]
    for coin, r in res.items():
        b = r["bets"]
        w = sum(x["won"] for x in b)
        flat = sum(x["per_contract"] for x in b)
        rule = f"{100 * r['agree'] / r['n_chk']:.1f}%" if r["n_chk"] else "?"
        ratio = r["move"] / btc_move if btc_move else float("nan")
        winp = f"{100 * w / len(b):.0f}%" if b else "-"
        avgpx = f"{100 * np.mean([x['price'] for x in b]):.0f}c" if b else "-"
        L.append(f"{coin:5} {r['windows']:>7} {r['quoted']:>6} {rule:>8} {ratio:>7.2f}x {len(b):>4} {w:>4} "
                 f"{winp:>5} {r['bank']:>9,.2f} {r['bank'] - 100:>+8.2f} {flat:>+10.2f} {avgpx:>6} {r['odd']:>4}")
    L += ["",
          "checks = checks with both a v4 prediction and a two-sided Kalshi quote.  rule ok = index-rebuilt result",
          "matches Kalshi's official result (checks the index data).  15m move = typical move vs BTC this week.",
          "1-contract = P&L if every bet had been 1 contract (size-free, comparable across coins).  odd = bets where",
          "Kalshi's mid was >40 points from v4 (the bot takes them; r38 skipped them).", "",
          "Day by day P&L ($):"]
    days = sorted({x["time"].date() for r in res.values() for x in r["bets"]})
    L.append(f"{'day':10} " + " ".join(f"{c:>8}" for c in res))
    for dd in days:
        L.append(f"{dd:%a %b %d} " + " ".join(f"{sum(x['pnl'] for x in r['bets'] if x['time'].date() == dd):>+8.2f}"
                                             for r in res.values()))
    L += ["", "By check (all coins except BTC, 1-contract P&L):"]
    for cp in CPS:
        xs = [x for c, r in res.items() if c != "BTC" for x in r["bets"] if x["cp"] == cp]
        if xs:
            L.append(f"  {cp // 60}:{cp % 60:02d}  {len(xs):4d} bets  win {100 * sum(x['won'] for x in xs) / len(xs):3.0f}%  "
                     f"{sum(x['per_contract'] for x in xs):+7.2f}")
    L += ["", "Price scaling (alt index x k, so v4's BTC-dollar inputs see BTC-sized numbers): "
          + ", ".join(f"{c} median {r['med']:,.4g} k={r['k']:,.4g}" for c, r in res.items())]
    if FAILED:
        L.append(f"WARNING: {len(FAILED)} API calls failed (first: {FAILED[0]}). Re-run to fill gaps.")
    L.append("Paste this whole report back to Claude.")
    out = "\n".join(L)
    print("\n" + out)
    open(os.path.join(HERE, "sim_week_report.txt"), "w").write(out + "\n")
    with open(os.path.join(HERE, "sim_week_bets.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["coin", "window_et", "check", "side", "contracts", "price", "won", "pnl", "kelly", "v4_p_up",
                     "kalshi_mid"])
        for coin, r in res.items():
            for x in r["bets"]:
                wr.writerow([coin, f"{x['time']:%Y-%m-%d %H:%M}", f"{x['cp'] // 60}:{x['cp'] % 60:02d}",
                             "Over" if x["side"] == "YES" else "Under", x["n"], x["price"], int(x["won"]), x["pnl"],
                             x["frac"], round(x["p"], 4), round(x["mid"], 4)])


if __name__ == "__main__":
    main()
