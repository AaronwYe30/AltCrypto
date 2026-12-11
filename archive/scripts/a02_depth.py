"""Alt-coin plan, step 2a: how much usable history does each 15-min crypto series have? (read-only, no orders)

The scout (a01) showed all six coins have complete 1-second index data for one recent hour. Before downloading
13 months of anything, this checks what decides whether a coin can be trained AND honestly tested:

  1. Kalshi price history. Probes the noon-ET window of every day back to Nov 2024 (by ticker, 100 per call) to find
     each series' first market, first day with real volume, and median volume per window by month.
     The walk-forward test needs Kalshi's real prices, so a coin is only testable from its first traded day.
     (BTC's markets start 2025-12-10, so BTC should show 2025-12-11 here: a sanity check of the method.)
  2. Index depth. One hour on the 1st of each month, back 25 months, for the coin's CF Benchmarks index.
     Training can reach back before the markets existed (windows rebuilt from the index, as for BTC v5).
  3. Real spread. Median YES bid/ask gap at minute 5 and minute 10, from 1-minute candlesticks of ~24 markets
     from the last 2 days. (Ignore the scout's spread column: it read one snapshot of a market with no quotes yet.)
  4. Typical 15-min move over 14 days instead of 2, and its ratio to BTC.

Run on the Mac from the KalshiBot folder, venv active (about 3-5 minutes; the bot can keep running):
    python research/alts/a02_depth.py
Writes research/alts/depth_report.txt. Uses the prod key only for the signed read-only index history call.
"""
import os
import statistics as st
import sys
import time
from datetime import date, datetime, timedelta, timezone

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from kalshi_live import signer_from_config  # noqa: E402

BASE, PREFIX = "https://external-api.kalshi.com/trade-api/v2", "/trade-api/v2"
SERIES = {"KXBTC15M": "BRTI", "KXETH15M": "ETHUSD_RTI", "KXSOL15M": "SOLUSD_RTI",
          "KXXRP15M": "XRPUSD_RTI", "KXDOGE15M": "DOGEUSD_RTI", "KXHYPE15M": "HYPEUSD_RTI"}
FIRST_DAY = date(2024, 11, 1)
MON = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
NOW = datetime.now(timezone.utc)
http = requests.Session()
signer, _msg = signer_from_config(ROOT)
failed = []


def get(path, params=None, auth=False, gap=0.12, _last=[0.0]):
    for attempt in range(6):
        wait = gap - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        h = signer.headers("GET", PREFIX + path) if (auth and signer) else {}
        try:
            r = http.get(BASE + path, params=params, headers=h, timeout=30)
        except requests.RequestException:
            time.sleep(2 * (attempt + 1))
            continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2 * (attempt + 1))
            continue
        if r.status_code != 200:
            failed.append(f"HTTP {r.status_code} {path}")
            return None
        return r.json() if r.text else {}
    failed.append(f"gave up {path}")
    return None


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def vol(m):
    v = f(m.get("volume_fp"))
    return v if v is not None else f(m.get("volume"))


def kfmt(v):
    if v is None:
        return "-"
    return f"{v / 1e6:.1f}M" if v >= 1e6 else (f"{v / 1e3:.0f}k" if v >= 1e3 else f"{v:.0f}")


# ---------------------------------------------------------------- 1. Kalshi price history (noon-ET window each day)
def daily_samples(s):
    days, d = [], FIRST_DAY
    while d < NOW.date():
        days.append(d)
        d += timedelta(days=1)
    by_ticker = {f"{s}-{d:%y}{MON[d.month - 1]}{d:%d}1200-00": d for d in days}
    tickers, found = list(by_ticker), {}
    for i in range(0, len(tickers), 100):
        chunk = ",".join(tickers[i:i + 100])
        for path in ("/historical/markets", "/markets"):
            for m in (get(path, {"tickers": chunk, "limit": 1000}) or {}).get("markets") or []:
                if m.get("ticker") in by_ticker:
                    found[by_ticker[m["ticker"]]] = vol(m) or 0.0
    return found


# ---------------------------------------------------------------- 2. index depth
def index_seconds(idx, when):
    d = get("/cfbenchmarks/history/values",
            {"id": idx, "timespan": "HOUR", "timestamp": when.strftime("%Y-%m-%dT%H:00:00.000Z")}, auth=True, gap=0.34)
    return sum(1 for p in (((d or {}).get("data") or {}).get("payload") or []) if int(p["time"]) % 1000 == 0)


def index_depth(idx):
    have, gaps = [], []
    for k in range(26):
        y, mth = NOW.year, NOW.month - k
        while mth <= 0:
            mth, y = mth + 12, y - 1
        when = datetime(y, mth, 1, 12, tzinfo=timezone.utc)
        (have if index_seconds(idx, when) >= 3000 else gaps).append(when)
    if not have:
        return "none", "-"
    first = min(have)
    holes = [g for g in gaps if g > first]
    return f"{first:%Y-%m}", (f"{len(holes)}: " + ",".join(f"{g:%y-%m}" for g in sorted(holes))[:20]) if holes else "0"


# ---------------------------------------------------------------- 3 + 4. recent markets: spread and typical move
def recent_settled(s, days):
    since = int((NOW - timedelta(days=days)).timestamp())
    out, cursor = [], ""
    for _ in range(10):
        d = get("/markets", {"series_ticker": s, "status": "settled", "min_close_ts": since,
                             "limit": 1000, "cursor": cursor}) or {}
        ms = d.get("markets") or []
        out += ms
        cursor = d.get("cursor") or ""
        if not cursor or not ms:
            break
    return sorted((m for m in out if m.get("open_time") and m.get("close_time")), key=lambda m: m["close_time"])


def spreads(s, markets):
    at = {5: [], 10: []}
    quoted = total = 0
    for m in markets:
        o, c = int(ts(m["open_time"]).timestamp()), int(ts(m["close_time"]).timestamp())
        params = {"start_ts": o, "end_ts": c, "period_interval": 1}
        d = get(f"/series/{s}/markets/{m['ticker']}/candlesticks", params)
        if not d or not d.get("candlesticks"):
            d = get(f"/historical/markets/{m['ticker']}/candlesticks", params) or {}
        by_end = {int(x["end_period_ts"]): x for x in d.get("candlesticks") or []}
        for minute in at:
            x = by_end.get(o + 60 * minute)
            if not x:
                continue
            total += 1
            b = f((x.get("yes_bid") or {}).get("close_dollars"))
            a = f((x.get("yes_ask") or {}).get("close_dollars"))
            if b is not None and a is not None and 0 < b < a < 1:
                at[minute].append((a - b) * 100)
                quoted += 1
    med = {k: (f"{st.median(v):.1f}¢" if v else "?") for k, v in at.items()}
    return med[5], med[10], (f"{100 * quoted / total:.0f}%" if total else "?")


rows, monthly, moves = [], {}, {}
for s, idx in SERIES.items():
    print(f"{s}: price history ...", flush=True)
    daily = daily_samples(s)
    traded = sorted(d for d, v in daily.items() if v > 0)
    first_mkt = f"{min(daily):%Y-%m-%d}" if daily else "none"
    first_tr = f"{traded[0]:%Y-%m-%d}" if traded else "none"
    months_px = f"{(NOW.date() - traded[0]).days / 30.44:.1f} mo" if traded else "0"
    by_month = {}
    for d, v in daily.items():
        by_month.setdefault(f"{d:%Y-%m}", []).append(v)
    monthly[s] = {k: st.median(v) for k, v in by_month.items()}
    print(f"{s}: index depth ({idx}) ...", flush=True)
    idx_from, idx_gaps = index_depth(idx) if signer else ("no key", "-")
    print(f"{s}: recent markets, spread ...", flush=True)
    rec = recent_settled(s, 14)
    mv = [abs(f(m.get("expiration_value")) - f(m.get("floor_strike"))) / f(m.get("floor_strike")) * 100
          for m in rec if f(m.get("floor_strike")) and f(m.get("expiration_value"))]
    moves[s] = (st.median(mv), len(mv)) if mv else (None, 0)
    last2 = [m for m in rec if ts(m["close_time"]) >= NOW - timedelta(days=2)][::8]
    sp5, sp10, q = spreads(s, last2)
    rows.append((s, first_mkt, first_tr, months_px, idx_from, idx_gaps, sp5, sp10, q))

btc_move = moves["KXBTC15M"][0]
lines = [f"Kalshi 15-min crypto depth check — {datetime.now():%Y-%m-%d %H:%M} local · prod key: "
         f"{'loaded' if signer else 'MISSING'}", ""]
hdr = (f"{'series':10} {'first mkt':>10} {'1st traded':>10} {'Kalshi px':>9} {'index from':>10} {'idx gaps':>9} "
       f"{'sprd@5m':>7} {'sprd@10m':>8} {'quoted':>6} {'14d move':>8} {'vs BTC':>6} {'n':>5}")
lines += [hdr, "-" * len(hdr)]
for s, fm, ft, mp, i_from, i_gaps, sp5, sp10, q in rows:
    mvv, n = moves[s]
    ratio = f"{mvv / btc_move:.2f}x" if (mvv and btc_move) else "?"
    lines.append(f"{s:10} {fm:>10} {ft:>10} {mp:>9} {i_from:>10} {i_gaps:>9} {sp5:>7} {sp10:>8} {q:>6} "
                 f"{(f'{mvv:.3f}%' if mvv else '?'):>8} {ratio:>6} {n:>5}")

all_months = sorted({k for v in monthly.values() for k in v})
lines += ["", "Median contracts traded in the noon-ET window, by month (one window per day; '-' = no market):", ""]
short = [s[2:-3] for s in SERIES]
lines.append(f"{'month':8} " + " ".join(f"{c:>7}" for c in short))
for mo in all_months:
    lines.append(f"{mo:8} " + " ".join(f"{kfmt(monthly[s].get(mo)):>7}" for s in SERIES))

lines += ["",
          "Kalshi px = months of real Kalshi prices since the first traded day: the most an honest walk-forward can use.",
          "index from = earliest month the CF Benchmarks history endpoint has data (training can use it before markets",
          "existed). idx gaps = months after that with a missing probe. sprd = median YES ask - bid at that minute when",
          "both sides were quoted; quoted = share of samples with a two-sided book. 14d move = median |settle-target|/target.",
          ""]
if failed:
    lines.append(f"WARNING: {len(failed)} API calls failed (first: {failed[0]}). Numbers above may be incomplete.")
lines.append("Paste this whole report back to Claude.")
out = "\n".join(lines)
print("\n" + out)
open(os.path.join(HERE, "depth_report.txt"), "w").write(out + "\n")
