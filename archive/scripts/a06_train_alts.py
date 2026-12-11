"""Alt-coin plan, step 6: train v1 + v4 for EACH alt coin with BTC's recipe (research/retrain_models.py, 2026-12-09):
  v1  the coin's most recent ~4,000 settled windows (about 6 weeks)             - 14 inputs, v1's L2 per check
  v4  every window from Nov 1 2025 up to where v1's window starts (no overlap)  - 24 inputs, v4's L2 per check
The hybrid is the average of the two, as the bot's --model hybrid. Same inputs as BTC (each coin's index rescaled to
BTC size month by month, as in a03/a05; only the `vol` input and the $12 rule care), same fitting (standardize, L2
logistic regression per check, Newton steps), same file format as the bot's model files.

Per coin:
  1. Dataset: every 15-min window from Nov 1 2025 (or the coin's first day of index data) to the last settled one:
     v4's inputs at the 0:05 / 1:00 / 5:00 / 10:00 checks, Kalshi's quotes, and the result (Kalshi's official result
     where a market existed, otherwise rebuilt from the index with Kalshi's rule, as in BTC's dataset).
     Cached per month in research/alts/history/<COIN>/feats/.
  2. CHECK: the recipe refitted without the last HOLDOUT days (default 7), scored on those days against Kalshi's own
     price and against BTC's model files used as-is. Lower log loss = better.
  3. Final fit on everything -> research/alts/models/<COIN>/direction_model_v1_<date>.json and ..._v4_<date>.json.
     The bot is not touched (it trades BTC only).

Data: the a05 download in research/alts/history/. On the Mac this first tops it up with the same resumable download
(NO_DOWNLOAD=1 skips that). BACKFILL=1 also downloads each coin's index from Nov 1 2025 up to its first Kalshi market,
so v4 can use the months before the market existed, as BTC's v4 does (about 2-3 hours; HYPE's index starts Apr 2026).
Run from the KalshiBot folder, venv active:
    caffeinate -i python research/alts/a06_train_alts.py
    NO_DOWNLOAD=1 python research/alts/a06_train_alts.py          (train on what's already downloaded)
    BACKFILL=1 caffeinate -i python research/alts/a06_train_alts.py
    COINS=XRP,DOGE ...    HOLDOUT=14 ...
Writes research/alts/train_report.txt. Places no orders.
"""
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import a05_sim_history as a5  # noqa: E402   (imports a03 and the bot module too)

a3, ET, UTC, CPS, M4 = a5.a3, a5.ET, a5.UTC, a5.CPS, a5.M4
RESEARCH, CACHE = a5.RESEARCH, a5.CACHE
N_V1 = 4000                                     # v1's window, in settled windows (retrain_models.py)
V4_FROM = datetime(2025, 11, 1, tzinfo=ET)      # v4 starts here (retrain_models.py)
HOLDOUT = int(os.environ.get("HOLDOUT", "7"))
TAU = {0: "900", 1: "840", 2: "600", 3: "300"}  # checks 0:05, 1:00, 5:00, 10:00
BTC_FILES = {"v1": os.path.join(RESEARCH, "direction_model.json"), "v4": os.path.join(RESEARCH, "direction_model_v4.json")}
BTC = {k: json.load(open(p)) for k, p in BTC_FILES.items()}
LAM = {k: {t: BTC[k]["models"][t]["lam"] for t in TAU.values()} for k in BTC}
FEAT_VERSION = 1
when = lambda t: datetime.fromtimestamp(int(t), ET).strftime("%Y-%m-%d %H:%M")  # noqa: E731
assert BTC["v1"]["names"] == M4["names"][:14] and BTC["v4"]["names"] == M4["names"], "model input names changed"


# =============================================================================================== dataset
def month_arrays(coin, mo, by_open, Q):
    """One month of windows: inputs at each check (M4 order; v1 uses the first 14), quotes, spot, target, result."""
    ms, me = a5.month_bounds(mo)
    d0 = (ms.astimezone(UTC) - timedelta(days=1)).replace(hour=0, minute=0, second=0)
    d1 = (me.astimezone(UTC) + timedelta(days=1)).replace(hour=0, minute=0, second=0)
    ix = a3.Index([os.path.join(CACHE, coin, "index")], d0, d1)
    lo, hi = int(ms.timestamp()), min(int(me.timestamp()), int(time.time()) // 900 * 900 - 900)
    if hi <= lo:
        return None
    med = ix.median(lo, hi)
    if not np.isfinite(med):
        return None
    ix.scale((a5.BTC_MED.get(mo) or a5.BTC_MED[max(a5.BTC_MED)]) / med)
    opens = np.arange(lo, hi, 900)
    n = len(opens)
    F, QQ, SP = np.full((n, 4, 24), np.nan), np.full((n, 4, 2), np.nan), np.full((n, 4), np.nan)
    K, Y, OFF = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, bool)
    for i, o in enumerate(opens):
        o, c = int(o), int(o) + 900
        k, s = ix.avg60(o), ix.avg60(c)
        m = by_open.get(o)
        if m:
            Y[i], OFF[i] = float(m["result"] == "yes"), True
        elif not (math.isnan(k) or math.isnan(s)):
            Y[i] = float(s > k)
        if math.isnan(k) or math.isnan(Y[i]):
            continue
        K[i] = k
        kp = [ix.avg60(o - 900 * j) for j in (1, 2, 3)]
        prev = 0.0 if math.isnan(kp[0]) else (1.0 if k >= kp[0] else -1.0)
        for ci, cp in enumerate(CPS):
            r = ix.v4(o + cp, cp, k, c, prev, kp)
            if r:
                F[i, ci], SP[i, ci] = r[2], r[1]
            if m and Q is not None:
                QQ[i, ci] = a3.quote(Q, m["ticker"], o, cp)
    return dict(OPEN=opens, Y=Y, OFF=OFF, K=K, F=F, Q=QQ, SPOT=SP, SCALE=np.full(n, ix.k))


def coin_dataset(coin, verbose=True):
    cdir = os.path.join(CACHE, coin)
    idir, fdir = os.path.join(cdir, "index"), os.path.join(cdir, "feats")
    if not os.path.isdir(idir) or not os.path.exists(os.path.join(cdir, "markets.jsonl")):
        return None
    days = sorted(f[:10] for f in os.listdir(idir) if f.endswith(".csv.gz"))
    if not days:
        return None
    os.makedirs(fdir, exist_ok=True)
    mk = [json.loads(l) for l in open(os.path.join(cdir, "markets.jsonl"))]
    by_open = {a3.ts(m["open_time"]): m for m in mk}
    first = max(V4_FROM.strftime("%Y-%m"), days[0][:7])
    cur = datetime.now(ET).strftime("%Y-%m")
    months, (y, m) = [], map(int, first.split("-"))
    while f"{y}-{m:02d}" <= cur:
        months.append(f"{y}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    Q, parts = None, []
    for mo in months:
        ms, me = a5.month_bounds(mo)
        cache = os.path.join(fdir, f"{mo}.npz")
        src = [os.path.join(idir, f"{(ms - timedelta(days=1)).astimezone(UTC) + timedelta(days=k):%Y-%m-%d}.csv.gz")
               for k in range(0, 34)] + [os.path.join(cdir, "done", mo), os.path.join(cdir, "candles", f"{mo}.jsonl")]
        newest = max([os.path.getmtime(p) for p in src if os.path.exists(p)] or [0])
        arr = None
        if os.path.exists(cache) and os.path.getmtime(cache) > newest and mo != cur:
            z = np.load(cache)
            if int(z["VERSION"]) == FEAT_VERSION:
                arr = {k: z[k] for k in z.files if k != "VERSION"} if len(z["OPEN"]) else None
                parts += [arr] if arr else []
                continue
        if Q is None:
            cf = [os.path.join(cdir, "candles.jsonl")]
            if os.path.isdir(os.path.join(cdir, "candles")):
                cf += sorted(os.path.join(cdir, "candles", f) for f in os.listdir(os.path.join(cdir, "candles")))
            Q = a3.load_quotes(cf)
        arr = month_arrays(coin, mo, by_open, Q)
        np.savez(cache, VERSION=FEAT_VERSION, **(arr or {"OPEN": np.zeros(0)}))
        if arr:
            parts.append(arr)
            if verbose:
                ok = np.isfinite(arr["F"][:, 2]).all(1)
                print(f"  {coin} {mo}: {len(arr['OPEN']):,} windows, {int(ok.sum()):,} with inputs, "
                      f"{int(arr['OFF'].sum()):,} Kalshi markets", flush=True)
    if not parts:
        return None
    ds = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    o = np.argsort(ds["OPEN"])
    return {k: v[o] for k, v in ds.items()}


def btc_dataset():
    """BTC's own dataset (research/history/dataset25...npz) in the same format, for validation and comparison."""
    d = np.load(a5.NPZ)
    X, E, Q, OPEN, Y, K = (d[k] for k in ("X", "E", "Q", "OPEN", "Y", "K"))
    NAMES, EXTRA = list(d["NAMES"]), list(d["EXTRA"])
    ei = {n: i for i, n in enumerate(EXTRA)}
    F = np.full(X.shape[:2] + (24,), np.nan)
    for ci in range(4):
        x, e = X[:, ci], E[:, ci]
        p1, p2, p3 = e[:, ei["prevz1"]], e[:, ei["prevz2"]], e[:, ei["prevz3"]]
        h = (p1 + p2 + p3) / math.sqrt(3)
        bu, be = (h > .5).astype(float), (h < -.5).astype(float)
        z, so = x[:, NAMES.index("z")], x[:, NAMES.index("since_open")]
        F[:, ci] = np.column_stack([x, p1, p2, p3, e[:, ei["trend30m"]], bu, be, z * bu, z * be, so * bu, so * be])
    o = np.argsort(OPEN)
    return dict(OPEN=OPEN[o], Y=Y[o], K=K[o], F=F[o], Q=Q[o], SPOT=E[o][:, :, ei["S"]],
                OFF=np.isfinite(Q[o, :, 0]).any(1), SCALE=np.ones(len(OPEN)))


# =============================================================================================== training (= retrain_models.py)
def inputs(ds, kind, ci):
    return ds["F"][:, ci, :14] if kind == "v1" else ds["F"][:, ci, :]


def fit(Z, y, lam):
    Xb = np.column_stack([np.ones(len(Z)), Z])
    w = np.zeros(Xb.shape[1])
    R = lam * np.eye(len(w))
    R[0, 0] = 0
    for _ in range(60):
        p = 1 / (1 + np.exp(-np.clip(Xb @ w, -30, 30)))
        st = np.linalg.solve((Xb * (p * (1 - p))[:, None]).T @ Xb + R, Xb.T @ (p - y) + R @ w)
        w -= st
        if np.abs(st).max() < 1e-9:
            break
    return w


def apply(m, F):
    return 1 / (1 + np.exp(-np.clip(m["w"][0] + ((F - np.array(m["mu"])) / np.array(m["sd"])) @ np.array(m["w"][1:]),
                                    -30, 30)))


def train(ds, end_ts, n_v1=N_V1):
    """v1 and v4 with data strictly before end_ts (retrain_models.train). Returns (models, ranges)."""
    OPEN, Y = ds["OPEN"], ds["Y"]
    settled = np.isfinite(Y) & (OPEN < end_ts)
    idx = np.nonzero(settled & np.isfinite(ds["F"][:, :, :14]).all((1, 2)))[0]
    if len(idx) < n_v1 + 100:
        return None, None
    v1_start = OPEN[idx[-n_v1]]
    rows = {"v1": settled & (OPEN >= v1_start), "v4": settled & (OPEN >= V4_FROM.timestamp()) & (OPEN < v1_start)}
    out = {}
    for kind in ("v1", "v4"):
        mods = {}
        for ci in range(4):
            F = inputs(ds, kind, ci)
            tr = rows[kind] & np.isfinite(F).all(1)
            mu, sd = F[tr].mean(0), F[tr].std(0)
            sd[sd < 1e-9] = 1
            lam = LAM[kind][TAU[ci]]
            w = fit((F[tr] - mu) / sd, Y[tr], lam)
            m = {"lam": lam, "w": w.tolist(), "mu": mu.tolist(), "sd": sd.tolist(), "n_train": int(tr.sum())}
            m["confident_if_abs_p_minus_half_at_least"] = float(np.quantile(np.abs(apply(m, F[tr]) - .5), .75))
            mods[TAU[ci]] = m
        out[kind] = mods
    r = {k: (when(OPEN[rows[k]][0]), when(OPEN[rows[k]][-1]), int(rows[k].sum())) for k in rows}
    return out, r


def predict(models, ds, ci):
    """(v1, v4, hybrid) probabilities of Over at check ci for every window (nan where inputs are missing)."""
    p1, p4 = (np.full(len(ds["OPEN"]), np.nan) for _ in range(2))
    for kind, arr in (("v1", p1), ("v4", p4)):
        F = inputs(ds, kind, ci)
        ok = np.isfinite(F).all(1)
        arr[ok] = apply(models[kind][TAU[ci]], F[ok])
    return p1, p4, (p1 + p4) / 2


def logloss(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def model_doc(coin, kind, models, rng, stamp, source):
    a, b, n = rng[kind]
    what = f"latest {N_V1} windows" if kind == "v1" else "Nov 1 2025 (or the first data) up to the start of v1's window"
    return {"names": BTC[kind]["names"], "taus": BTC[kind]["taus"], "models": models[kind], "coin": coin,
            "trained_on": f"{coin}: {a} -> {b} ET, {n:,} windows ({what}); research/alts/a06_train_alts.py on {stamp}, {source}",
            "input_scaling": "the coin's index x (BTC's median price / the coin's median price) for the month, so the "
                             "BTC-dollar parts (vol input, $12 rule) mean the same % move as on BTC",
            "coinbase_vol_scale": 1.0}


# =============================================================================================== backfill (optional)
def backfill(coins):
    """Download each coin's 1-second index from Nov 1 2025 up to its first Kalshi market (resumable)."""
    from kalshi_live import signer_from_config
    a5.signer, msg = signer_from_config(a3.ROOT)
    print(f"Backfill - Kalshi key: {msg}")
    if a5.signer is None:
        sys.exit("The index history needs the prod key (read-only).")
    tasks = []
    with ThreadPoolExecutor(6) as pool:
        for coin in coins:
            mfile = os.path.join(CACHE, coin, "markets.jsonl")
            if not os.path.exists(mfile):
                continue
            first = min(a3.ts(json.loads(l)["open_time"]) for l in open(mfile))
            idx, mode = a3.SERIES[coin][1], a5.index_mode(a3.SERIES[coin][1])
            os.makedirs(os.path.join(CACHE, coin, "index"), exist_ok=True)
            day = (V4_FROM.astimezone(UTC) - timedelta(days=1)).replace(hour=0, minute=0, second=0)
            n = 0
            while day.timestamp() < first:
                fn = os.path.join(CACHE, coin, "index", f"{day:%Y-%m-%d}.csv.gz")
                if not a3.index_day_final(fn, day):
                    tasks.append(pool.submit(a5.fetch_index_day, idx, day, fn, mode))
                    n += 1
                day += timedelta(days=1)
            print(f"  {coin}: {n} days of index to fetch before its first market ({mode})", flush=True)
        for k, f in enumerate(as_completed(tasks), 1):
            if f.result() is None:
                a5.FAILED.append("index day")
            if k % 20 == 0 or k == len(tasks):
                print(f"    {k}/{len(tasks)} days", flush=True)


# =============================================================================================== main
def main():
    coins = [c for c in a5.ALTS if c in os.environ.get("COINS", ",".join(a5.ALTS)).split(",")]
    if os.environ.get("NO_DOWNLOAD") != "1":
        a5.COINS = coins
        a5.download()
        if os.environ.get("BACKFILL") == "1":
            backfill(coins)
    stamp = datetime.now(ET).strftime("%Y-%m-%d")
    L = [f"Per-coin v1 + v4 (BTC's recipe, research/retrain_models.py) - {datetime.now(ET):%Y-%m-%d %H:%M} ET", ""]
    rows = []
    for coin in coins:
        ds = coin_dataset(coin)
        if ds is None:
            L.append(f"{coin}: no data")
            continue
        OPEN, Y = ds["OPEN"], ds["Y"]
        last = OPEN[np.isfinite(Y)].max()
        cut = last - HOLDOUT * 86400 + 900
        chk, crng = train(ds, cut)
        final, rng = train(ds, last + 1)
        if final is None or chk is None:
            L.append(f"{coin}: not enough windows to train")
            continue
        # ---- check on the last HOLDOUT days: everything scored on the same windows (two-sided quote, spread <= 5c)
        sc = {k: [] for k in ("v1", "v4", "hybrid", "BTC files", "Kalshi", "bot blend", "BTC-file blend")}
        yy = []
        for ci in range(4):
            te = np.isfinite(Y) & (OPEN >= cut)
            p1, p4, ph = predict(chk, ds, ci)
            b1, b4, bh = predict({k: BTC[k]["models"] for k in BTC}, ds, ci)
            yb, ya = ds["Q"][:, ci, 0], ds["Q"][:, ci, 1]
            te &= np.isfinite(ph) & np.isfinite(yb) & np.isfinite(ya) & (yb > 0) & (ya < 1) & (ya - yb <= .05)
            mid = (yb + ya) / 2
            for k, v in (("v1", p1), ("v4", p4), ("hybrid", ph), ("BTC files", bh), ("Kalshi", mid),
                         ("bot blend", .5 * mid + .5 * ph), ("BTC-file blend", .5 * mid + .5 * bh)):
                sc[k].append(v[te])
            yy.append(Y[te])
        y = np.concatenate(yy)
        s = {k: logloss(np.concatenate(v), y) for k, v in sc.items()}
        fdir = os.path.join(HERE, "models", coin)
        os.makedirs(fdir, exist_ok=True)
        src = f"data through {when(last)} ET"
        for kind in ("v1", "v4"):
            json.dump(model_doc(coin, kind, final, rng, stamp, src),
                      open(os.path.join(fdir, f"direction_model_{kind}_{stamp}.json"), "w"), indent=1)
        rows.append((coin, rng, crng, s, len(y), last))
    L.append(f"CHECK: refitted without the last {HOLDOUT} days, scored on them (log loss, lower = better; same windows "
             f"for every column: checks with a two-sided Kalshi quote)")
    hdr = (f"{'coin':5} {'checks':>6} {'v1':>7} {'v4':>7} {'hybrid':>7} {'BTC files':>9} {'Kalshi':>7} "
           f"{'bot blend':>9} {'BTC-file blend':>14}")
    L += [hdr, "-" * len(hdr)]
    for coin, rng, crng, s, n, last in rows:
        L.append(f"{coin:5} {n:>6,} {s['v1']:>7.4f} {s['v4']:>7.4f} {s['hybrid']:>7.4f} {s['BTC files']:>9.4f} "
                 f"{s['Kalshi']:>7.4f} {s['bot blend']:>9.4f} {s['BTC-file blend']:>14.4f}")
    L += ["bot blend = 50/50 Kalshi's mid + the coin's hybrid (what the bot bets on); beating Kalshi's own log loss",
          "is the sign of an edge. BTC files = BTC's v1 + v4 used as-is on this coin.", "",
          f"Final models (data through the last settled window) -> research/alts/models/<COIN>/direction_model_v1|v4_{stamp}.json"]
    for coin, rng, crng, s, n, last in rows:
        L.append(f"  {coin:5} v1 {rng['v1'][0]} -> {rng['v1'][1]} ET ({rng['v1'][2]:,} windows)   "
                 f"v4 {rng['v4'][0]} -> {rng['v4'][1]} ET ({rng['v4'][2]:,} windows)")
    if a5.FAILED:
        L.append(f"\nWARNING: {len(a5.FAILED)} downloads failed (first: {a5.FAILED[0]}); re-run to fill them in.")
    out = "\n".join(L)
    print("\n" + out)
    open(os.path.join(HERE, "train_report.txt"), "w").write(out + "\n")


if __name__ == "__main__":
    main()
