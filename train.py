"""Train v1 + v4 for each coin with KalshiBot's recipe (its research/retrain_models.py of 2026-12-09, copied here):
  v1  the coin's most recent ~4,000 settled windows (about 6 weeks)             - 14 inputs, v1's L2 per check
  v4  every window from Nov 1 2025 up to where v1's window starts (no overlap)  - 24 inputs, v4's L2 per check
The hybrid = the average of the two. Same fitting (standardize, L2 logistic regression per check, Newton steps) and
the same file format as the BTC bot's model files.

Per coin:
  1. Dataset: every 15-min window from Nov 1 2025 (or the coin's first day of index data) to the last settled one -
     the 24 inputs at the 0:05 / 1:00 / 5:00 / 10:00 checks, Kalshi's quotes, and the result (Kalshi's official
     result where a market existed, otherwise rebuilt from the index with Kalshi's rule). Cached per month in
     data/<COIN>/feats/.
  2. CHECK: the recipe refitted without the last HOLDOUT days (default 7), scored on those days against Kalshi's own
     price. Lower log loss = better; the bot's blend beating Kalshi's own number is the sign of an edge.
  3. Final fit on everything -> models/<COIN>/direction_model_v1_<date>.json and ..._v4_<date>.json.

First tops up the data (download.py); NO_DOWNLOAD=1 skips that, BACKFILL=1 also fetches the index back to Nov 1 2025.
    caffeinate -i python train.py          NO_DOWNLOAD=1 python train.py          COINS=XRP,DOGE ...   HOLDOUT=14 ...
Writes reports/train_report.txt. Places no orders.
"""
import json
import math
import os
import time
from datetime import datetime, timedelta

import numpy as np

import common as C

HOLDOUT = int(os.environ.get("HOLDOUT", "7"))
FEAT_VERSION = 3          # 3 = `vol` as % volatility (scale-free, so the live bots compute the same inputs)
CI_TAU = {0: "900", 1: "840", 2: "600", 3: "300"}


# =============================================================================================== dataset
def month_arrays(coin, mo, by_open, Q):
    ms, me = C.month_bounds(mo)
    d0 = (ms.astimezone(C.UTC) - timedelta(days=1)).replace(hour=0, minute=0, second=0)
    d1 = (me.astimezone(C.UTC) + timedelta(days=1)).replace(hour=0, minute=0, second=0)
    ix = C.Index(os.path.join(C.DATA, coin, "index"), d0, d1)
    lo, hi = int(ms.timestamp()), min(int(me.timestamp()), int(time.time()) // 900 * 900 - 900)
    if hi <= lo:
        return None
    med = ix.median(lo, hi)
    if not np.isfinite(med):
        return None
    ix.scale(C.REF_PRICE / med)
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
        for ci, cp in enumerate(C.CPS):
            r = ix.features(o + cp, k, c, prev, kp)
            if r:
                F[i, ci], SP[i, ci] = r
            if m and Q is not None:
                QQ[i, ci] = C.quote(Q, m["ticker"], o, cp)
    return dict(OPEN=opens, Y=Y, OFF=OFF, K=K, F=F, Q=QQ, SPOT=SP, SCALE=np.full(n, ix.k))


def coin_dataset(coin, verbose=True):
    cdir = os.path.join(C.DATA, coin)
    idir, fdir = os.path.join(cdir, "index"), os.path.join(cdir, "feats")
    if not os.path.isdir(idir) or not os.path.exists(os.path.join(cdir, "markets.jsonl")):
        return None
    days = sorted(f[:10] for f in os.listdir(idir) if f.endswith(".csv.gz"))
    if not days:
        return None
    os.makedirs(fdir, exist_ok=True)
    by_open = {C.ts(m["open_time"]): m for m in map(json.loads, open(os.path.join(cdir, "markets.jsonl")))}
    first, cur = max(C.V4_FROM.strftime("%Y-%m"), days[0][:7]), datetime.now(C.ET).strftime("%Y-%m")
    months = []
    y, m = map(int, first.split("-"))
    while f"{y}-{m:02d}" <= cur:
        months.append(f"{y}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    Q, parts = None, []
    for mo in months:
        ms, _ = C.month_bounds(mo)
        cache = os.path.join(fdir, f"{mo}.npz")
        src = [os.path.join(idir, f"{(ms - timedelta(days=1)).astimezone(C.UTC) + timedelta(days=k):%Y-%m-%d}.csv.gz")
               for k in range(34)] + [os.path.join(cdir, "done", mo), os.path.join(cdir, "candles", f"{mo}.jsonl")]
        newest = max([os.path.getmtime(p) for p in src if os.path.exists(p)] or [0])
        if os.path.exists(cache) and os.path.getmtime(cache) > newest and mo != cur:
            z = np.load(cache)
            if int(z["VERSION"]) == FEAT_VERSION:
                if len(z["OPEN"]):
                    parts.append({k: z[k] for k in z.files if k != "VERSION"})
                continue
        if Q is None:
            cf = os.path.join(cdir, "candles")
            Q = C.load_quotes(sorted(os.path.join(cf, f) for f in os.listdir(cf)) if os.path.isdir(cf) else [])
        arr = month_arrays(coin, mo, by_open, Q)
        np.savez(cache, VERSION=FEAT_VERSION, **(arr or {"OPEN": np.zeros(0)}))
        if arr:
            parts.append(arr)
            if verbose:
                print(f"  {coin} {mo}: {len(arr['OPEN']):,} windows, {int(np.isfinite(arr['F'][:, 2]).all(1).sum()):,} "
                      f"with inputs, {int(arr['OFF'].sum()):,} Kalshi markets", flush=True)
    if not parts:
        return None
    ds = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    o = np.argsort(ds["OPEN"])
    return {k: v[o] for k, v in ds.items()}


# =============================================================================================== training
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


def train(ds, end_ts, n_v1=C.N_V1):
    """v1 and v4 with data strictly before end_ts. Returns (models, ranges), or (None, None) if too little data."""
    OPEN, Y = ds["OPEN"], ds["Y"]
    settled = np.isfinite(Y) & (OPEN < end_ts)
    idx = np.nonzero(settled & np.isfinite(ds["F"][:, :, :14]).all((1, 2)))[0]
    if len(idx) < n_v1 + 100:
        return None, None
    v1_start = OPEN[idx[-n_v1]]
    rows = {"v1": settled & (OPEN >= v1_start), "v4": settled & (OPEN >= C.V4_FROM.timestamp()) & (OPEN < v1_start)}
    out = {}
    for kind in ("v1", "v4"):
        mods = {}
        for ci in range(4):
            F = inputs(ds, kind, ci)
            tr = rows[kind] & np.isfinite(F).all(1)
            mu, sd = F[tr].mean(0), F[tr].std(0)
            sd[sd < 1e-9] = 1
            lam = C.LAM[kind][CI_TAU[ci]]
            w = fit((F[tr] - mu) / sd, Y[tr], lam)
            m = {"lam": lam, "w": w.tolist(), "mu": mu.tolist(), "sd": sd.tolist(), "n_train": int(tr.sum())}
            m["confident_if_abs_p_minus_half_at_least"] = float(np.quantile(np.abs(apply(m, F[tr]) - .5), .75))
            mods[CI_TAU[ci]] = m
        out[kind] = mods
    return out, {k: (C.when(OPEN[rows[k]][0]), C.when(OPEN[rows[k]][-1]), int(rows[k].sum())) for k in rows}


def predict(models, ds, ci):
    """(v1, v4, hybrid) probability of Over at check ci for every window (nan where inputs are missing)."""
    p1, p4 = (np.full(len(ds["OPEN"]), np.nan) for _ in range(2))
    for kind, arr in (("v1", p1), ("v4", p4)):
        F = inputs(ds, kind, ci)
        ok = np.isfinite(F).all(1)
        arr[ok] = apply(models[kind][CI_TAU[ci]], F[ok])
    return p1, p4, (p1 + p4) / 2


def logloss(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def model_doc(coin, kind, models, rng, stamp, source):
    a, b, n = rng[kind]
    what = f"latest {C.N_V1} windows" if kind == "v1" else "Nov 1 2025 (or the first data) up to the start of v1's window"
    return {"names": C.NAMES[:14] if kind == "v1" else C.NAMES, "taus": C.TAUS, "models": models[kind], "coin": coin,
            "series": C.SERIES[coin][0], "index": C.SERIES[coin][1],
            "trained_on": f"{coin}: {a} -> {b} ET, {n:,} windows ({what}); AltCrypto/train.py on {stamp}, {source}",
            "input_scaling": f"inputs are price ratios; vol = log({C.REF_PRICE:,.0f} x 1-second volatility / price); the "
                             f"index is scaled to about {C.REF_PRICE:,.0f} (common.Index.features computes them)",
            "feature_version": FEAT_VERSION,
            "coinbase_vol_scale": 1.0}


# =============================================================================================== main
def main():
    coins = C.coins_from_env()
    if os.environ.get("NO_DOWNLOAD") != "1":
        import download
        download.download(coins)
        if os.environ.get("BACKFILL") == "1":
            download.backfill(coins)
    stamp = datetime.now(C.ET).strftime("%Y-%m-%d")
    L = [f"Per-coin v1 + v4 (KalshiBot's retrain recipe) - {datetime.now(C.ET):%Y-%m-%d %H:%M} ET", ""]
    rows = []
    for coin in coins:
        ds = coin_dataset(coin)
        if ds is None:
            L.append(f"{coin}: no data")
            continue
        OPEN, Y = ds["OPEN"], ds["Y"]
        last = OPEN[np.isfinite(Y)].max()
        cut = last - HOLDOUT * 86400 + 900
        chk, _ = train(ds, cut)
        final, rng = train(ds, last + 1)
        if final is None or chk is None:
            L.append(f"{coin}: not enough windows to train")
            continue
        sc = {k: [] for k in ("v1", "v4", "hybrid", "Kalshi", "bot blend")}
        yy = []
        for ci in range(4):
            p1, p4, ph = predict(chk, ds, ci)
            yb, ya = ds["Q"][:, ci, 0], ds["Q"][:, ci, 1]
            te = (np.isfinite(Y) & (OPEN >= cut) & np.isfinite(ph) & np.isfinite(yb) & np.isfinite(ya) & (yb > 0)
                  & (ya < 1) & (ya - yb <= .05))
            mid = (yb + ya) / 2
            for k, v in (("v1", p1), ("v4", p4), ("hybrid", ph), ("Kalshi", mid),
                         ("bot blend", C.MARKET_WEIGHT * mid + (1 - C.MARKET_WEIGHT) * ph)):
                sc[k].append(v[te])
            yy.append(Y[te])
        y = np.concatenate(yy)
        s = {k: logloss(np.concatenate(v), y) for k, v in sc.items()}
        fdir = os.path.join(C.MODELS, coin)
        os.makedirs(fdir, exist_ok=True)
        for kind in ("v1", "v4"):
            json.dump(model_doc(coin, kind, final, rng, stamp, f"data through {C.when(last)} ET"),
                      open(os.path.join(fdir, f"direction_model_{kind}_{stamp}.json"), "w"), indent=1)
        rows.append((coin, rng, s, len(y)))
    L.append(f"CHECK: refitted without the last {HOLDOUT} days, scored on them (log loss, lower = better; same windows "
             f"in every column: checks with a two-sided Kalshi quote, spread <= 5c)")
    hdr = f"{'coin':5} {'checks':>6} {'v1':>7} {'v4':>7} {'hybrid':>7} {'Kalshi':>7} {'bot blend':>9}  blend vs Kalshi"
    L += [hdr, "-" * len(hdr)]
    for coin, rng, s, n in rows:
        d = s["bot blend"] - s["Kalshi"]
        L.append(f"{coin:5} {n:>6,} {s['v1']:>7.4f} {s['v4']:>7.4f} {s['hybrid']:>7.4f} {s['Kalshi']:>7.4f} "
                 f"{s['bot blend']:>9.4f}  {d:+.4f} ({'better' if d < 0 else 'worse'})")
    L += ["bot blend = 50/50 Kalshi's mid + the coin's hybrid (what a bet would be based on).", "",
          f"Final models -> models/<COIN>/direction_model_v1|v4_{stamp}.json"]
    for coin, rng, s, n in rows:
        L.append(f"  {coin:5} v1 {rng['v1'][0]} -> {rng['v1'][1]} ET ({rng['v1'][2]:,} windows)   "
                 f"v4 {rng['v4'][0]} -> {rng['v4'][1]} ET ({rng['v4'][2]:,} windows)")
    if C.FAILED:
        L.append(f"\nWARNING: {len(C.FAILED)} downloads failed (first: {C.FAILED[0]}); run it again to fill them in.")
    out = "\n".join(L)
    print("\n" + out)
    os.makedirs(C.REPORTS, exist_ok=True)
    open(os.path.join(C.REPORTS, "train_report.txt"), "w").write(out + "\n")


if __name__ == "__main__":
    main()
