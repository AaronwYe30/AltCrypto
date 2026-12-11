"""Alt-coin plan, step 7: what would each coin's OWN models (a06, BTC's recipe) have made over the past DAYS days
(default 14), betting the bot's way?  Read-only, uses the data a05/a06 downloaded; places no orders.

HONEST BY CONSTRUCTION: for each coin, v1 and v4 are refitted with the a06 recipe on data from BEFORE the simulated
period only (v1 = the 4,000 windows just before it, v4 = Nov 1 2025 up to v1's start). Tonight's models would have
seen these days - their v1 covers the last ~6 weeks - so they can't be scored on them.
Rules = the bot now (Dec 9 2026): bet on the hybrid (average of v1 and v4), blended 50/50 with Kalshi's mid, 2c minimum
edge after fee + 1c slippage, $12 rule (same % of price on every coin), two-sided live quote, one bet per window, max
10% of cash, Kelly switch (half-Kelly at 5:00, quarter elsewhere), losing brake OFF (BRAKE=1 turns it on).
$100 fresh per coin at the start. v1 alone and v4 alone are shown for comparison. BTC uses its own dataset
(research/history/dataset25...npz) the same way, so it ends when that file was built.

Run from the KalshiBot folder (after a06):   python research/alts/a07_sim_alt_models.py
    DAYS=7 ...   SINCE=2026-11-28 ...   (start date, ET midnight)
Writes research/alts/sim_alt_models_report.txt and sim_alt_models_bets.csv.
"""
import csv
import os
import sys
from collections import defaultdict
from datetime import datetime, timedelta

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import a06_train_alts as a6  # noqa: E402

a5, bot, ET, CPS = a6.a5, a6.a5.bot, a6.ET, a6.CPS
BRAKE = os.environ.get("BRAKE") == "1"


def records(ds, models, since):
    """Windows from `since` on, with (hybrid, bid, ask, spot, v1, v4) at each check."""
    P = [a6.predict(models, ds, ci) for ci in range(4)]
    out = []
    for i in np.where(np.isfinite(ds["Y"]) & (ds["OPEN"] >= since) & ds["OFF"])[0]:
        out.append({"open": int(ds["OPEN"][i]), "y": bool(ds["Y"][i]), "k": ds["K"][i],
                    "chk": {cp: (P[ci][2][i], ds["Q"][i, ci, 0], ds["Q"][i, ci, 1], ds["SPOT"][i, ci], P[ci][0][i],
                                 P[ci][1][i]) for ci, cp in enumerate(CPS)}})
    return out


def simulate(recs, which):
    bank, pending, daily, bets = 100.0, None, defaultdict(float), []
    for w in recs:
        o = w["open"]
        t = datetime.fromtimestamp(o, ET)
        day = t.date()
        losing = BRAKE and sum(daily[day - timedelta(days=q)] for q in range(1, 15)) < 0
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
            frac = bot.KELLY_BY_CHECK.get(cp, bot.KELLY_FRACTION) * (bot.LOSING_BRAKE_FACTOR if losing else 1)
            b = bot.plan_bet(bot.MARKET_WEIGHT * mid + (1 - bot.MARKET_WEIGHT) * p, ya, round(1 - yb, 4),
                             bank - (pending[2] if pending else 0.0), fraction=frac)
            if not b:
                continue
            won = (b["bet_side"] == "YES") == w["y"]
            per_c = (1 if won else 0) - b["bet_price"] - bot.kalshi_fee(1, b["bet_price"])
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
    now = datetime.now(ET)
    if os.environ.get("SINCE"):
        y, m, d = map(int, os.environ["SINCE"].split("-"))
        since = datetime(y, m, d, tzinfo=ET)
    else:
        since = (now - timedelta(days=int(os.environ.get("DAYS", "14")))).replace(hour=0, minute=0, second=0,
                                                                                microsecond=0)
    s_ts = int(since.timestamp())
    coins = ["BTC"] + [c for c in a5.ALTS if c in os.environ.get("COINS", ",".join(a5.ALTS)).split(",")]
    res = {}
    for coin in coins:
        ds = a6.btc_dataset() if coin == "BTC" else a6.coin_dataset(coin, verbose=False)
        if ds is None:
            continue
        models, rng = a6.train(ds, s_ts)
        if models is None:
            print(f"{coin}: not enough data before {since:%b %d}")
            continue
        recs = records(ds, models, s_ts)
        if not recs:
            continue
        r = {"rng": rng, "end": datetime.fromtimestamp(recs[-1]["open"] + 900, ET), "windows": len(recs)}
        for label, which in (("hybrid", 0), ("v1", 4), ("v4", 5)):
            r[label] = simulate(recs, which)
        y = np.array([w["y"] for w in recs for cp in (60, 300, 600) if np.isfinite(w["chk"][cp][0])
                      and np.isfinite(w["chk"][cp][1]) and 0 < w["chk"][cp][1] < w["chk"][cp][2] < 1], float)
        ph = np.array([w["chk"][cp][0] for w in recs for cp in (60, 300, 600) if np.isfinite(w["chk"][cp][0])
                       and np.isfinite(w["chk"][cp][1]) and 0 < w["chk"][cp][1] < w["chk"][cp][2] < 1])
        mid = np.array([(w["chk"][cp][1] + w["chk"][cp][2]) / 2 for w in recs for cp in (60, 300, 600)
                        if np.isfinite(w["chk"][cp][0]) and np.isfinite(w["chk"][cp][1])
                        and 0 < w["chk"][cp][1] < w["chk"][cp][2] < 1])
        r["ll"] = (a6.logloss(ph, y), a6.logloss(mid, y), a6.logloss(.5 * ph + .5 * mid, y), len(y))
        res[coin] = r
        print(f"  {coin}: {len(recs):,} windows, hybrid ends ${r['hybrid'][0]:.2f}", flush=True)

    L = [f"Each coin's own v1 + v4 (a06 recipe), fitted on data BEFORE {since:%a %b %d %Y} only, then bet the bot's "
         f"way from {since:%b %d} 00:00 ET to the end of the data",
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
        if coin != "BTC":
            tot += bank - 100
        ll = r["ll"]
        L.append(f"{coin:5} {r['end']:%b %d %H:%M} {len(b):>5} {w:>4} {(100 * w / len(b)) if b else 0:>4.0f}% "
                 f"{(100 * np.mean([x['price'] for x in b])) if b else 0:>5.0f}c {bank - 100:>+9.2f} {flat:>+10.2f} "
                 f"{(100 * flat / len(b)) if b else 0:>+5.1f}c {r['v1'][0] - 100:>+10.2f} {r['v4'][0] - 100:>+10.2f}  "
                 f"{ll[0]:>10.4f} / {ll[1]:.4f} / {ll[2]:.4f}")
    L.append(f"{'':5} 5 alts together (each with its own $100): {tot:+.2f}")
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
    open(os.path.join(HERE, "sim_alt_models_report.txt"), "w").write(out + "\n")
    with open(os.path.join(HERE, "sim_alt_models_bets.csv"), "w", newline="") as fh:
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
