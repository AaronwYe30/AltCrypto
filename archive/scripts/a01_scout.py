"""Scout Kalshi's other 15-minute crypto markets before building a model for any of them (read-only, no orders).

For each series it reports:
  * settlement index (parsed from the market rules) and exchange shard
  * how many markets settled in the last ~2 days, median volume per market, current bid/ask spread
  * typical 15-min move, as a % of price (from settled markets: |final - target| / target)
  * whether Kalshi's CF Benchmarks history endpoint returns 1-second index data for that coin
    (that history is what the BTC model was trained on; no history = no model)

Run on the Mac from the KalshiBot folder, venv active (about a minute):
    python research/alts/a01_scout.py
Writes research/alts/scout_report.txt. Uses the prod key only for the signed read-only history call.
"""
import os
import re
import statistics as st
import sys
import time
from datetime import datetime, timedelta, timezone

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from kalshi_live import signer_from_config  # noqa: E402

BASE, PREFIX = "https://external-api.kalshi.com/trade-api/v2", "/trade-api/v2"
SERIES = ["KXBTC15M", "KXETH15M", "KXSOL15M", "KXXRP15M", "KXDOGE15M", "KXHYPE15M"]
http = requests.Session()
signer, _msg = signer_from_config(ROOT)


def get(path, params=None, auth=False):
    for attempt in range(5):
        time.sleep(0.25)
        h = signer.headers("GET", PREFIX + path) if (auth and signer) else {}
        try:
            r = http.get(BASE + path, params=params, headers=h, timeout=20)
        except requests.RequestException:
            time.sleep(2 * (attempt + 1))
            continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2 * (attempt + 1))
            continue
        return r.status_code, (r.json() if r.text else {})
    return None, {}


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def index_ids(rules, series):
    m = re.search(r"CF Benchmarks'?\s*([A-Z_]+)", rules or "")
    found = m.group(1) if m else None
    coin = series[2:-3]
    cands = [found] if found else []
    cands += ["BRTI"] if coin == "BTC" else [f"{coin}USD_RTI", f"{coin}USDRTI"]
    return [c for i, c in enumerate(cands) if c and c not in cands[:i]]


def history_seconds(idx):
    hour = (datetime.now(timezone.utc) - timedelta(hours=2)).replace(minute=0, second=0, microsecond=0)
    code, d = get("/cfbenchmarks/history/values",
                  {"id": idx, "timespan": "HOUR", "timestamp": hour.strftime("%Y-%m-%dT%H:00:00.000Z")}, auth=True)
    if code != 200:
        return 0, code
    pts = ((d or {}).get("data") or {}).get("payload") or []
    return sum(1 for p in pts if int(p["time"]) % 1000 == 0), code


lines = [f"Kalshi 15-min crypto scout — {datetime.now():%Y-%m-%d %H:%M} local · prod key: {'loaded' if signer else 'MISSING'}", ""]
hdr = f"{'series':11} {'index':12} {'shard':>5} {'settled 2d':>10} {'med vol/mkt':>11} {'spread':>7} {'typ 15m move':>12} {'history':>14}"
lines += [hdr, "-" * len(hdr)]
for s in SERIES:
    code, d = get("/markets", {"series_ticker": s, "status": "open", "limit": 1})
    mk = (d or {}).get("markets") or []
    if not mk:
        lines.append(f"{s:11} not found / no open market (HTTP {code})")
        continue
    m = mk[0]
    rules = (m.get("rules_primary") or "") + " " + (m.get("rules_secondary") or "")
    bid, ask = f(m.get("yes_bid_dollars") or m.get("yes_bid")), f(m.get("yes_ask_dollars") or m.get("yes_ask"))
    if bid and bid > 1: bid, ask = bid / 100, (ask or 0) / 100
    spread = f"{(ask - bid) * 100:.0f}¢" if bid is not None and ask is not None else "?"
    since = int((datetime.now(timezone.utc) - timedelta(days=2)).timestamp())
    _, sd = get("/markets", {"series_ticker": s, "status": "settled", "min_close_ts": since, "limit": 300})
    sm = (sd or {}).get("markets") or []
    vols = [v for v in (f(x.get("volume_fp") or x.get("volume")) for x in sm) if v is not None]
    moves = []
    for x in sm:
        k, e = f(x.get("floor_strike")), f(x.get("expiration_value"))
        if k and e:
            moves.append(abs(e - k) / k * 100)
    hist = "no key"
    if signer:
        hist = "none"
        for idx in index_ids(rules, s):
            n, c = history_seconds(idx)
            if n:
                hist = f"{idx}: {n}s/h"
                break
            hist = f"none (HTTP {c})"
    idx_name = (index_ids(rules, s) or ["?"])[0]
    lines.append(f"{s:11} {idx_name:12} {str(m.get('exchange_index', '?')):>5} {len(sm):>10} "
                 f"{(f'${st.median(vols):,.0f}' if vols else '?'):>11} {spread:>7} "
                 f"{(f'{st.median(moves):.3f}%' if moves else '?'):>12} {hist:>14}")
lines += ["", "typ 15m move = median |settle - target| / target over the last 2 days (higher = more volatile).",
          "history = 1-second index values Kalshi returned for one recent hour (3,600 = complete)."]
out = "\n".join(lines)
print(out)
open(os.path.join(HERE, "scout_report.txt"), "w").write(out + "\n")
