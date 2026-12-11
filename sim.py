"""What would each coin's own models (train.py's recipe) have made over the past DAYS days (default 14)?
Read-only: uses data/ only, places no orders.

HONEST BY CONSTRUCTION: v1 and v4 are refitted for each coin on data from BEFORE the simulated period only (v1 = the
4,000 windows just before it, v4 = Nov 1 2025 up to v1's start). Today's models would have seen these days - their v1
covers the last ~6 weeks - so they can't be scored on them.
Betting rules = KalshiBot's as of 2026-12-09 (copied into common.py): bet on the hybrid (average of v1 and v4) blended
50/50 with Kalshi's mid, 2c minimum edge after fee + 1c slippage, no bet within 0.02% of the target, two-sided quote,
one bet per window, max 10% of cash, Kelly switch (half-Kelly at 5:00, quarter elsewhere), losing brake off
(BRAKE=1 turns it on). $100 fresh per coin. v1 alone and v4 alone are shown for comparison.

    python sim.py          DAYS=7 python sim.py          SINCE=2026-11-28 python sim.py          COINS=XRP,DOGE ...
Writes reports/sim_report.txt and reports/sim_bets.csv.
"""
import csv
import os
from collections import defaultdict
from datetime import datetime, timedelta

import numpy as np

import common as C
import train as T

BRAKE = os.environ.get("BRAKE") == "1"


def records(ds, models, since):
    """Windows with a Kalshi market from `since` on: (hybrid, bid, ask, spot, v1, v4) at each check."""
    P = [T.predict(models, ds, ci) for ci in range(4)]
    out = []
    for i in np.where(np.isfinite(ds["Y"]) & (ds["OPEN"] >= since) & ds["OFF"])[0]:
        out.append({"open": int(ds["OPEN"][i]), "y": bool(ds["Y"][i]), "k": ds["K"][i],
                    "chk": {cp: (P[ci][2][i], ds["Q"][i, ci, 0], ds["Q"][i, ci, 1], ds["SPOT"][i, ci], P[ci][0][i],
                                 P[ci][1][i]) for ci, cp in enumerate(C.CPS)}})
    return out


def simulate(recs, which):
    bank, pending, daily, bets = 100.0, None, defaultdict(float), []
    for w in recs:
        o = w["open"]
        t = datetime.fromtimestamp(o, C.ET)
        day = t.date()
        losing = BRAKE and sum(daily[day - timedelta(days=q)] for q in range(1, C.LOSING_BRAKE_DAYS + 1)) < 0
        for cp in C.CPS:
            if pending and o + cp >= pending[0]:
                bank += pending[1]
                pending = None
            c = w["chk"][cp]
            p, yb, ya, spot = c[which], c[1], c[2], c[3]
            if not np.isfinite(p) or not np.isfinite(yb) or yb <= 0 or ya <= 0 or ya >= 1:
                continue
            gap = spot - w["k"]
            if not np.isfinite(gap) or abs(gap) < C.NEAR_LINE_FRAC * w["k"]:
                continue
            mid = (yb + ya) / 2
            frac = C.KELLY_BY_CHECK.get(cp, C.KELLY_FRACTION) * (C.LOSING_BRAKE_FACTOR if losing else 1)
            b = C.plan_bet(C.MARKET_WEIGHT * mid + (1 - C.MARKET_WEIGHT) * p, ya, round(1 - yb, 4),
                           bank - (pending[2] if pending else 0.0), fraction=frac)
            if not b:
                continue
            won = (b["bet_side"] == "YES") == w["y"]
            per_c = (1 if won else 0) - b["bet_price"] - C.kalshi_fee(1, b["bet_price"])
            daily[day] += per_c
            pnl = round((b["bet_contracts"] if won else 0) - b["bet_cost"] - b["bet_fee"], 2)
            if pending:
                bank += pending[1]
            pending = (o + 915, pnl, b["bet_cost"] + b["bet_fee"])
            bets.append(dict(t=t, cp=cp, side=b["bet_side"], n=b["bet_contracts"], price=b["bet_price"], won=won,
                             pnl=pnl, per_contract=per_c, frac=frac, p=p, mid=mid))
            break
    if pending:
        bank += pending[1]
    return bank, bets


def main():
    if os.environ.get("SINCE"):
        y, m, d = map(int, os.environ["SINCE"].split("-"))
        since = datetime(y, m, d, tzinfo=C.ET)
    else:
        since = (datetime.now(C.ET) - timedelta(days=int(os.environ.get("DAYS", "14")))).replace(
            hour=0, minute=0, second=0, microsecond=0)
    s_ts = int(since.timestamp())
    res = {}
    for coin in C.coins_from_env():
        ds = T.coin_dataset(coin, verbose=False)
        if ds is None:
            continue
        models, rng = T.train(ds, s_ts)
        if models is None:
            print(f"{coin}: not enough data before {since:%b %d}")
            continue
        recs = records(ds, models, s_ts)
        if not recs:
            continue
        r = {"rng": rng, "end": datetime.fromtimestamp(recs[-1]["open"] + 900, C.ET)}
        for label, which in (("hybrid", 0), ("v1", 4), ("v4", 5)):
            r[label] = simulate(recs, which)
        ok = [(w, cp) for w in recs for cp in (60, 300, 600) if np.isfinite(w["chk"][cp][0])
              and np.isfinite(w["chk"][cp][1]) and 0 < w["chk"][cp][1] < w["chk"][cp][2] < 1]
        y = np.array([w["y"] for w, _ in ok], float)
        ph = np.array([w["chk"][cp][0] for w, cp in ok])
        mid = np.array([(w["chk"][cp][1] + w["chk"][cp][2]) / 2 for w, cp in ok])
        r["ll"] = (T.logloss(ph, y), T.logloss(mid, y), T.logloss(C.MARKET_WEIGHT * mid + (1 - C.MARKET_WEIGHT) * ph, y))
        res[coin] = r
        print(f"  {coin}: {len(recs):,} windows, hybrid ends ${r['hybrid'][0]:.2f}", flush=True)

    L = [f"Each coin's own v1 + v4, fitted on data BEFORE {since:%a %b %d %Y} only, then bet the bot's way from "
         f"{since:%b %d} 00:00 ET to the end of the data",
         f"$100 fresh per coin; hybrid = average of v1 and v4; 50/50 with Kalshi's mid; Kelly switch; losing brake "
         f"{'ON' if BRAKE else 'OFF'}; Kalshi 1-minute prices", ""]
    hdr = (f"{'coin':5} {'to':>12} {'bets':>5} {'won':>4} {'win%':>5} {'avg px':>6} {'hybrid $':>9} {'1-contract':>10} "
           f"{'c/bet':>6} {'v1 alone $':>10} {'v4 alone $':>10}  {'log loss: hybrid / Kalshi / blend':>34}")
    L += [hdr, "-" * len(hdr)]
    tot = 0.0
    for coin, r in res.items():
        bank, b = r["hybrid"]
        w = sum(x["won"] for x in b)
        flat = sum(x["per_contract"] for x in b)
        tot += bank - 100
        ll = r["ll"]
        L.append(f"{coin:5} {r['end']:%b %d %H:%M} {len(b):>5} {w:>4} {(100 * w / len(b)) if b else 0:>4.0f}% "
                 f"{(100 * np.mean([x['price'] for x in b])) if b else 0:>5.0f}c {bank - 100:>+9.2f} {flat:>+10.2f} "
                 f"{(100 * flat / len(b)) if b else 0:>+5.1f}c {r['v1'][0] - 100:>+10.2f} {r['v4'][0] - 100:>+10.2f}  "
                 f"{ll[0]:>10.4f} / {ll[1]:.4f} / {ll[2]:.4f}")
    L.append(f"{'':5} all coins together (each with its own $100): {tot:+.2f}")
    L += ["", "Training windows used (all before the simulated period):"]
    for coin, r in res.items():
        L.append(f"  {coin:5} v1 {r['rng']['v1'][0]} -> {r['rng']['v1'][1]} ({r['rng']['v1'][2]:,})   "
                 f"v4 {r['rng']['v4'][0]} -> {r['rng']['v4'][1]} ({r['rng']['v4'][2]:,})")
    L += ["", "Day by day, hybrid ($):"]
    days = sorted({x["t"].date() for r in res.values() for x in r["hybrid"][1]})
    L.append(f"{'day':10} " + " ".join(f"{c:>8}" for c in res))
    for dd in days:
        L.append(f"{dd:%a %b %d} " + " ".join(f"{sum(x['pnl'] for x in r['hybrid'][1] if x['t'].date() == dd):>+8.2f}"
                                             for r in res.values()))
    L += ["", "log loss on the 1:00 / 5:00 / 10:00 checks with a two-sided quote: the blend (what the bot bets on)",
          "beating Kalshi's own number is the sign of an edge. Two weeks is a small sample - treat $ as noisy."]
    out = "\n".join(L)
    print("\n" + out)
    os.makedirs(C.REPORTS, exist_ok=True)
    open(os.path.join(C.REPORTS, "sim_report.txt"), "w").write(out + "\n")
    with open(os.path.join(C.REPORTS, "sim_bets.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["coin", "window_et", "check", "side", "contracts", "price", "won", "pnl", "kelly", "hybrid_p_up",
                     "kalshi_mid"])
        for coin, r in res.items():
            for x in r["hybrid"][1]:
                wr.writerow([coin, f"{x['t']:%Y-%m-%d %H:%M}", f"{x['cp'] // 60}:{x['cp'] % 60:02d}",
                             "Over" if x["side"] == "YES" else "Under", x["n"], x["price"], int(x["won"]), x["pnl"],
                             x["frac"], round(x["p"], 4), round(x["mid"], 4)])


if __name__ == "__main__":
    main()
