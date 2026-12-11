"""One-screen summary of the five coin bots (reads production/<COIN>/predictions.csv; changes nothing).

    python status.py

Per coin: running or not, this session's paper bets and bankroll, and the pre-registered test H-ALT1
(HYPOTHESES.md): after 150 settled paper bets, PASS if the average result per contract is at least +2.0c after fees
AND the bot's final probability has a lower log loss than Kalshi's own price on the 1:00 / 5:00 / 10:00 checks.
"""
import csv
import math
import os

import common as C

N_TEST, MIN_C = 150, 2.0


def alive(pid_file):
    try:
        os.kill(int(open(pid_file).read().strip()), 0)
        return True
    except (OSError, ValueError):
        return False


def main():
    print(f"{'coin':5} {'bot':8} {'session bets':>12} {'won':>4} {'P&L':>8} {'bankroll':>9}   "
          f"H-ALT1: {'settled':>7} {'c/bet':>6} {'log loss final / Kalshi':>24}  verdict")
    for coin in C.SERIES:
        d = os.path.join(C.ROOT, "production", coin)
        p = os.path.join(d, "predictions.csv")
        run = "running" if alive(os.path.join(d, "bot.pid")) else "stopped"
        if not os.path.exists(p):
            print(f"{coin:5} {run:8} (no data yet)")
            continue
        rows = list(csv.DictReader(open(p)))
        sess = rows[-1]["session_id"] if rows else ""
        sb = [r for r in rows if r["session_id"] == sess and r.get("bet_side")]
        sd = [r for r in sb if r.get("result")]
        start = float(rows[-1]["session_start_bankroll"]) if rows else 0
        pnl = sum(float(r["bet_pnl"]) for r in sd)
        allb = [r for r in rows if r.get("bet_side") and r.get("result")]
        per = [(1.0 if float(r["bet_payout"]) > 0 else 0.0) - float(r["bet_price"]) - C.kalshi_fee(1, float(r["bet_price"]))
               for r in allb]
        cbet = 100 * sum(per) / len(per) if per else float("nan")
        chk = [r for r in rows if r.get("result") and r["checkpoint"] in ("1:00", "5:00", "10:00")
               and r.get("final_p_up") and r.get("kalshi_p_up")]

        def ll(key):
            s = 0.0
            for r in chk:
                q = min(max(float(r[key]), 1e-4), 1 - 1e-4)
                s -= math.log(q if r["result"] == "Over" else 1 - q)
            return s / len(chk) if chk else float("nan")

        lf, lk = ll("final_p_up"), ll("kalshi_p_up")
        if len(per) < N_TEST:
            verdict = f"running ({len(per)}/{N_TEST})"
        else:
            verdict = "PASS" if (cbet >= MIN_C and lf < lk) else "FAIL"
        print(f"{coin:5} {run:8} {len(sb):>12} {sum(float(r['bet_payout']) > 0 for r in sd):>4} {pnl:>+8.2f} "
              f"{start + pnl:>9.2f}   {len(per):>15} {cbet:>+5.1f}c {lf:>11.4f} / {lk:.4f}  {verdict}")


if __name__ == "__main__":
    main()
