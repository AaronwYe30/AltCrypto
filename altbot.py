"""AltCrypto paper bot for ONE coin - KalshiBot's approach, with the coin's own v1 + v4 models and the hybrid.

    python altbot.py --coin XRP                 (asks for the starting paper bankroll)
    python altbot.py --coin XRP --bankroll 100
    bash run_all.sh                             (all five coins in the background)    python status.py    bash stop_all.sh

PAPER ONLY: it reads Kalshi's prices and the coin's index and never sends an order.

Every 15-minute window, at 0:05, 1:00, 5:00 and 10:00 (like KalshiBot):
  * inputs: the same 24 numbers the models were trained on, computed by the same code (common.Index.features) from
    the coin's 1-second CF Benchmarks index (Kalshi's live feed, backfilled from Kalshi's history at startup)
  * probability of Over: v1, v4 and the hybrid (their average) from models/<COIN>/ (newest pair from train.py)
  * final probability = 50/50 Kalshi's mid and the hybrid; paper bet with the bot's rules (2c minimum edge after fee
    + 1c slippage, no bet within 0.02% of the target, two-sided quote, one bet per window, max 10% of cash, Kelly
    switch: half-Kelly at 5:00, quarter elsewhere; losing brake only with --losing-brake)
  * settled from Kalshi's official result (index rule only as a last resort)
Files: production/<COIN>/predictions.csv (one row per check), predictions.xlsx (green = right, red = wrong),
bot_log.txt. Each run is a session with its own starting bankroll; earlier sessions stay in the files.
"""
import argparse
import csv
import json
import math
import os
import signal
import sys
import time
from datetime import datetime

import numpy as np

import common as C

ROOT = C.ROOT
COLUMNS = ["window_start_et", "window_end_et", "checkpoint", "ticker", "target", "spot", "prediction", "confidence",
           "result", "settle_value", "correct", "final_p_up", "hybrid_p_up", "v1_p_up", "v4_p_up", "kalshi_yes_bid",
           "kalshi_yes_ask", "kalshi_p_up", "quote_source", "bet_side", "bet_price", "bet_contracts", "bet_cost",
           "bet_fee", "bet_kelly", "bet_payout", "bet_pnl", "bankroll_after", "no_bet_reason", "predicted_at_et",
           "open_ts", "session_id", "session_start_bankroll", "models"]


# =============================================================================================== models
def load_models(coin):
    d = os.path.join(C.MODELS, coin)
    dates = sorted({f.split("_")[-1][:-5] for f in os.listdir(d) if f.startswith("direction_model_")}) if os.path.isdir(d) else []
    for stamp in reversed(dates):
        paths = {k: os.path.join(d, f"direction_model_{k}_{stamp}.json") for k in ("v1", "v4")}
        if all(os.path.exists(p) for p in paths.values()):
            m = {k: json.load(open(p)) for k, p in paths.items()}
            if all(x.get("feature_version") == 3 for x in m.values()):
                return m, stamp
    sys.exit(f"No usable models for {coin} in models/{coin}/ - run: NO_DOWNLOAD=1 python train.py")


def prob(model, F):
    w, mu, sd = model["w"], model["mu"], model["sd"]
    z = w[0] + sum(w[i + 1] * (F[i] - mu[i]) / sd[i] for i in range(len(mu)))
    return 1 / (1 + math.exp(-max(-30, min(30, z))))


def et(ts):
    return datetime.fromtimestamp(ts, C.ET)


# =============================================================================================== the bot (source-agnostic)
class CoinBot:
    """All decisions live here; a `source` supplies time-stamped data, so the same code runs live and on history.
    source.index_points() -> [(second_ms, value)];  source.market(open_ts) -> {"ticker", "floor_strike"} or None;
    source.quote(ticker, open_ts, cp) -> (yes_bid, yes_ask, how);  source.result(ticker) -> ("yes"|"no", value) or None
    """

    def __init__(self, coin, bankroll, source, out_dir, models, stamp, log=print, brake=False, write_files=True):
        self.coin, self.source, self.out_dir, self.log = coin, source, out_dir, log
        self.models, self.stamp, self.brake, self.write_files = models, stamp, brake, write_files
        self.start = float(bankroll)
        self.session = datetime.now(C.ET).strftime("%Y%m%d-%H%M%S")
        self.rows = self._load_rows() if write_files else []
        self.done = set()          # (open_ts, cp) checks already handled
        self.bet_windows = set()   # open_ts with a bet this session
        self.next_result_try = {}

    # ---------------------------------------------------------------- bookkeeping
    def _load_rows(self):
        p = os.path.join(self.out_dir, "predictions.csv")
        return list(csv.DictReader(open(p))) if os.path.exists(p) else []

    def session_rows(self):
        return [r for r in self.rows if r.get("session_id") == self.session]

    def cash(self):
        """Paper cash this session: start + settled bet P&L - money tied up in unsettled bets."""
        c = self.start
        for r in self.session_rows():
            if r.get("bet_side"):
                c += float(r["bet_pnl"]) if r.get("result") else -(float(r["bet_cost"]) + float(r["bet_fee"]))
        return c

    def bankroll(self):
        return self.start + sum(float(r["bet_pnl"]) for r in self.session_rows() if r.get("bet_side") and r.get("result"))

    def losing(self, day):
        """Losing brake (optional): this session's per-contract P&L over the previous 14 days < 0."""
        lo = day.toordinal() - C.LOSING_BRAKE_DAYS
        tot = 0.0
        for r in self.session_rows():
            if r.get("bet_side") and r.get("result"):
                d = et(int(r["open_ts"])).date().toordinal()
                if lo <= d < day.toordinal():
                    px = float(r["bet_price"])
                    tot += (1.0 if float(r["bet_payout"]) > 0 else 0.0) - px - C.kalshi_fee(1, px)
        return tot < 0

    # ---------------------------------------------------------------- one step
    def step(self, now):
        self.settle(now)
        o = int(now) // 900 * 900
        for cp in C.CPS:
            if (o, cp) in self.done or now < o + cp:
                continue
            self.done.add((o, cp))
            if now - (o + cp) <= 30:              # started mid-window: earlier checks are skipped, not back-filled
                self.check(o, cp, now)

    def check(self, o, cp, now):
        m = self.source.market(o)
        if not m:
            self.log(f"{self.coin} {et(o):%H:%M} window: no Kalshi market found (skipped)")
            return
        pts = self.source.index_points()
        row = {"window_start_et": f"{et(o):%Y-%m-%d %H:%M}", "window_end_et": f"{et(o + 900):%Y-%m-%d %H:%M}",
               "checkpoint": f"{cp // 60}:{cp % 60:02d}", "ticker": m["ticker"], "open_ts": o,
               "predicted_at_et": f"{et(now):%Y-%m-%d %H:%M:%S}", "session_id": self.session,
               "session_start_bankroll": self.start, "models": self.stamp}
        p1 = p4 = ph = math.nan
        k_raw = spot_raw = math.nan
        if pts and pts[-1][0] // 1000 >= int(now) - 30:
            ix = C.Index.from_points([p for p in pts if p[0] // 1000 <= int(now)], end_s=int(now))
            last = ix.raw[np.isfinite(ix.raw)][-1]
            ix.scale(C.REF_PRICE / last)
            k = ix.avg60(o)
            if math.isnan(k) and m.get("floor_strike"):
                k = float(m["floor_strike"]) * ix.k
            if not math.isnan(k):
                kp = [ix.avg60(o - 900 * j) for j in (1, 2, 3)]
                prev = 0.0 if math.isnan(kp[0]) else (1.0 if k >= kp[0] else -1.0)
                r = ix.features(int(now), k, o + 900, prev, kp)
                k_raw = k / ix.k
                if r:
                    F, S = r
                    spot_raw = S / ix.k
                    key = C.TAU[cp]
                    p1 = prob(self.models["v1"]["models"][key], F[:14])
                    p4 = prob(self.models["v4"]["models"][key], F)
                    ph = (p1 + p4) / 2
        yb, ya, how = self.source.quote(m["ticker"], o, cp)
        mid = (yb + ya) / 2 if np.isfinite(yb) and np.isfinite(ya) else math.nan
        final = ph if math.isnan(mid) else C.MARKET_WEIGHT * mid + (1 - C.MARKET_WEIGHT) * ph
        row.update(target=f"{k_raw:.6g}" if np.isfinite(k_raw) else "", spot=f"{spot_raw:.6g}" if np.isfinite(spot_raw) else "",
                   v1_p_up=_f(p1), v4_p_up=_f(p4), hybrid_p_up=_f(ph), kalshi_yes_bid=_f(yb), kalshi_yes_ask=_f(ya),
                   kalshi_p_up=_f(mid), final_p_up=_f(final), quote_source=how or "")
        if np.isfinite(final):
            row["prediction"] = "Over" if final >= 0.5 else "Under"
            row["confidence"] = f"{max(final, 1 - final):.4f}"
        reason = self.decide(o, cp, row, ph, yb, ya, mid, k_raw, spot_raw)
        row["no_bet_reason"] = reason or ""
        self.rows.append(row)
        self.save()
        self.say_check(row, cp)

    def decide(self, o, cp, row, p, yb, ya, mid, k, spot):
        """The bot's rules (identical to sim.py). Returns a no-bet reason, or None when a paper bet was made."""
        if o in self.bet_windows:
            return "already bet this window"
        if not np.isfinite(p):
            return "model warming up / index data missing"
        if not (np.isfinite(yb) and yb > 0 and np.isfinite(ya) and 0 < ya < 1):
            return "no two-sided Kalshi quote"
        if not np.isfinite(spot) or abs(spot - k) < C.NEAR_LINE_FRAC * k:
            return "price within 0.02% of the target"
        frac = C.KELLY_BY_CHECK.get(cp, C.KELLY_FRACTION)
        if self.brake and self.losing(et(o).date()):
            frac *= C.LOSING_BRAKE_FACTOR
        b = C.plan_bet(C.MARKET_WEIGHT * mid + (1 - C.MARKET_WEIGHT) * p, ya, round(1 - yb, 4), self.cash(),
                       fraction=frac)
        if not b:
            return "no edge after fees"
        self.bet_windows.add(o)
        row.update(bet_side="Over" if b["bet_side"] == "YES" else "Under", bet_price=b["bet_price"],
                   bet_contracts=b["bet_contracts"], bet_cost=b["bet_cost"], bet_fee=b["bet_fee"], bet_kelly=frac)
        return None

    # ---------------------------------------------------------------- settlement
    def settle(self, now):
        pending = {}
        for r in self.rows:
            if r.get("session_id") == self.session and not r.get("result"):
                pending.setdefault(int(r["open_ts"]), []).append(r)
        for o, rs in sorted(pending.items()):
            if now < o + 915 or now < self.next_result_try.get(o, 0):
                continue
            res = self.source.result(rs[0]["ticker"])
            if not res:
                self.next_result_try[o] = now + 20
                continue
            outcome, value = res
            won_side = "Over" if outcome == "yes" else "Under"
            for r in rs:
                r["result"], r["settle_value"] = won_side, value if value is not None else ""
                if r.get("prediction"):
                    r["correct"] = "TRUE" if r["prediction"] == won_side else "FALSE"
                if r.get("bet_side"):
                    n, cost, fee = int(r["bet_contracts"]), float(r["bet_cost"]), float(r["bet_fee"])
                    payout = n if r["bet_side"] == won_side else 0
                    r["bet_payout"], r["bet_pnl"] = payout, f"{payout - cost - fee:.2f}"
            for r in rs:
                if r.get("bet_side"):
                    r["bankroll_after"] = f"{self.bankroll():.2f}"
                    self.say_settle(r)
            self.save(xlsx=True)

    # ---------------------------------------------------------------- output
    def save(self, xlsx=False):
        if not self.write_files:
            return
        os.makedirs(self.out_dir, exist_ok=True)
        p = os.path.join(self.out_dir, "predictions.csv")
        with open(p + ".tmp", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
            w.writeheader()
            w.writerows(self.rows)
        os.replace(p + ".tmp", p)
        if xlsx:
            write_xlsx(self.rows, os.path.join(self.out_dir, "predictions.xlsx"), self.coin, self.log)

    def say_check(self, r, cp):
        p = lambda k: f"{100 * float(r[k]):.0f}%" if r.get(k) else "-"  # noqa: E731
        head = f"{self.coin} {r['window_start_et'][11:]} window, {r['checkpoint']} check:"
        if r.get("spot") and r.get("target"):
            s, k = float(r["spot"]), float(r["target"])
            head += f" {self.coin} {s:,.6g} vs target {k:,.6g} ({100 * (s / k - 1):+.3f}%)"
        line = (f"{head} | hybrid {p('hybrid_p_up')} Over (v1 {p('v1_p_up')}, v4 {p('v4_p_up')}) | "
                f"Kalshi {p('kalshi_p_up')} | final {p('final_p_up')}")
        if r.get("bet_side"):
            line += (f"\n    PAPER BET: {r['bet_contracts']} x {r['bet_side']} at {100 * float(r['bet_price']):.0f}c "
                     f"(cost ${float(r['bet_cost']) + float(r['bet_fee']):.2f}, Kelly {r['bet_kelly']}) | cash ${self.cash():.2f}")
        else:
            line += f"\n    no bet: {r['no_bet_reason']}"
        self.log(line)

    def say_settle(self, r):
        res = "WON" if float(r["bet_payout"]) > 0 else "lost"
        self.log(f"{self.coin} {r['window_start_et'][11:]} window settled {r['result'].upper()} | paper bet {r['bet_side']} "
                 f"{res} {float(r['bet_pnl']):+.2f} | bankroll ${self.bankroll():.2f} (started ${self.start:.2f})")

    def summary(self):
        bets = [r for r in self.session_rows() if r.get("bet_side")]
        done = [r for r in bets if r.get("result")]
        won = sum(float(r["bet_payout"]) > 0 for r in done)
        pnl = sum(float(r["bet_pnl"]) for r in done)
        return (f"{self.coin}: {len(bets)} paper bets this session ({len(done)} settled, {won} won), P&L {pnl:+.2f}, "
                f"bankroll ${self.bankroll():.2f} (started ${self.start:.2f})")


def _f(x):
    return f"{x:.4f}" if isinstance(x, float) and np.isfinite(x) else ""


def write_xlsx(rows, path, coin, log=print):
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill
    except ImportError:
        return
    green, red = PatternFill("solid", fgColor="C6EFCE"), PatternFill("solid", fgColor="FFC7CE")
    wb = Workbook()
    ws = wb.active
    ws.title = "Checks"
    cols = ["window_start_et", "checkpoint", "target", "spot", "prediction", "confidence", "result", "correct",
            "hybrid_p_up", "v1_p_up", "v4_p_up", "kalshi_p_up", "final_p_up", "bet_side", "bet_contracts", "bet_price",
            "bet_pnl", "bankroll_after", "no_bet_reason", "session_id"]
    ws.append(cols)
    for c in ws[1]:
        c.font = Font(bold=True)
    for r in rows:
        ws.append([r.get(c, "") for c in cols])
        if r.get("correct"):
            fill = green if r["correct"] == "TRUE" else red
            for c in ws[ws.max_row]:
                c.fill = fill
    bs = wb.create_sheet("Bets")
    bcols = ["window_start_et", "checkpoint", "bet_side", "bet_contracts", "bet_price", "bet_fee", "result", "bet_pnl",
             "bankroll_after", "session_id"]
    bs.append(bcols)
    for c in bs[1]:
        c.font = Font(bold=True)
    for r in rows:
        if r.get("bet_side"):
            bs.append([r.get(c, "") for c in bcols])
            if r.get("result"):
                fill = green if float(r.get("bet_payout") or 0) > 0 else red
                for c in bs[bs.max_row]:
                    c.fill = fill
    try:
        wb.save(path + ".tmp.xlsx")
        os.replace(path + ".tmp.xlsx", path)
    except OSError as e:
        log(f"(couldn't write {os.path.basename(path)} - is it open in Excel? {e})")


# =============================================================================================== live source
class LiveSource:
    def __init__(self, coin, feed, log):
        self.coin, self.series, self.feed, self.log = coin, C.SERIES[coin][0], feed, log
        self.markets = {}

    def index_points(self):
        return self.feed.index_points()

    def market(self, o):
        if o not in self.markets:
            d = C.get("/markets", {"series_ticker": self.series, "status": "open", "limit": 20}) or {}
            for m in (d.get("markets") or []) if d is not C.NOT_FOUND else []:
                try:
                    mo = C.ts(m["open_time"])
                except (KeyError, ValueError):
                    continue
                self.markets.setdefault(mo, {"ticker": m["ticker"], "floor_strike": m.get("floor_strike")})
            if o in self.markets:
                self.feed.track([self.markets[o]["ticker"]] + [v["ticker"] for t, v in self.markets.items() if t > o][:1])
        return self.markets.get(o)

    def quote(self, ticker, o, cp):
        q = self.feed.quote(ticker)
        if q and time.time() * 1000 - q[2] < 15_000:
            return q[0], q[1], "live"
        d = C.get(f"/markets/{ticker}", {}) or {}
        m = d.get("market") if d is not C.NOT_FOUND else None
        if m:
            try:
                return float(m["yes_bid_dollars"]), float(m["yes_ask_dollars"]), "rest"
            except (KeyError, TypeError, ValueError):
                pass
        return math.nan, math.nan, None

    def result(self, ticker):
        d = C.get(f"/markets/{ticker}", {}) or {}
        m = d.get("market") if d is not C.NOT_FOUND else None
        if m and m.get("result") in ("yes", "no"):
            return m["result"], m.get("expiration_value")
        return None


def ask_bankroll():
    while True:
        try:
            ans = input("How much paper money do you want to start with? [$100]: ").strip()
        except EOFError:
            ans = ""
        ans = ans.replace("$", "").replace(",", "")
        if not ans:
            return 100.0
        try:
            if float(ans) > 0:
                return float(ans)
        except ValueError:
            pass
        print("Please enter a positive dollar amount, e.g. 100 or 250.50")


def main():
    ap = argparse.ArgumentParser(description="AltCrypto paper bot for one coin (no orders, ever).")
    ap.add_argument("--coin", required=True, choices=list(C.SERIES))
    ap.add_argument("--bankroll", type=float)
    ap.add_argument("--losing-brake", action="store_true", help="halve bets while this session's 14-day P&L is negative")
    a = ap.parse_args()
    coin, index_id = a.coin, C.SERIES[a.coin][1]
    out = os.path.join(ROOT, "production", coin)
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "bot_log.txt"), "a")

    def log(msg):
        line = f"[{datetime.now(C.ET):%m-%d %H:%M:%S}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    open(os.path.join(out, "bot.pid"), "w").write(str(os.getpid()))
    models, stamp = load_models(coin)
    bankroll = a.bankroll if a.bankroll else ask_bankroll()
    C.API["signer"], msg = C.signer_from_config()
    if C.API["signer"] is None:
        sys.exit(msg)
    import live
    log(f"AltCrypto {coin} paper bot - models {stamp} (v1: {models['v1']['trained_on'].split(';')[0]}; "
        f"v4: {models['v4']['trained_on'].split(';')[0]}) - paper bankroll ${bankroll:,.2f} - NO real orders")
    feed = live.LiveFeed(C.API["signer"], index_id, log=log)
    n = feed.seed(live.fetch_index_history(C.API["signer"], index_id, hours=3, log=log))
    log(f"{index_id}: {n:,} seconds of history loaded")
    feed.start()
    bot = CoinBot(coin, bankroll, LiveSource(coin, feed, log), out, models, stamp, log=log, brake=a.losing_brake)
    stop = {"now": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))      # stop_all.sh: save and exit cleanly
    signal.signal(signal.SIGINT, lambda *_: stop.update(now=True))       # Ctrl-C (background jobs start with it off)
    last_beat, last_refill = time.time(), 0.0                            # first "(alive)" line after 30 min
    try:
        while not stop["now"]:
            now = time.time()
            pts = feed.index_points()
            if pts and now - last_refill > 300:          # fill gaps after a disconnect (at most every 5 minutes)
                t = np.array([p[0] for p in pts]) // 1000
                recent = t[t > now - 3900]
                if len(recent) < 3600:
                    feed.seed(live.fetch_index_history(C.API["signer"], index_id, hours=2, log=log))
                    last_refill = now
            bot.step(now)
            if now - last_beat > 1800:
                log(f"(alive) {bot.summary()} | stream {'OK' if feed.healthy() else 'DOWN'}")
                last_beat = now
            time.sleep(max(0.05, 1.25 - (time.time() % 1.0)))   # just after each whole second
    except KeyboardInterrupt:
        pass
    bot.save(xlsx=True)
    log("Stopped. " + bot.summary())


if __name__ == "__main__":
    main()
