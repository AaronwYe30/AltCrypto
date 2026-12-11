"""Alt-coin plan, step 4a: save the WALK-FORWARD v4 models (one per month) so alt coins can be scored honestly.

For each month M from Dec 2025 on, v4 is retrained on BTC windows from Nov 2025 up to the end of month M-1 only,
with the v4 file's inputs and L2 strengths - exactly r31_sim_toggle.py's walk-forward (and r35's cached P4). A window
in month M is then scored by a model that never saw month M, on BTC or anything else.

Data: research/history/dataset25_from2025-11_to2026-12.npz (local, no download).
Run:  python3 research/alts/a04_walkforward_models.py   (~1 minute)
Writes research/alts/v4_walkforward.json  and checks it against r35's cached predictions (history/wf_preds_v4_r35.npz).
"""
import json
import math
import os
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESEARCH = os.path.dirname(HERE)
ET = ZoneInfo("America/New_York")
LAM = {5: 10000, 60: 100, 300: 100, 600: 1}          # the v4 file's L2 strengths (r31)
M4 = json.load(open(os.path.join(RESEARCH, "direction_model_v4.json")))

_d = np.load(os.path.join(RESEARCH, "history", "dataset25_from2025-11_to2026-12.npz"))
d = {k: _d[k] for k in _d.files}
X, E, Q, OPEN, Y = (d[k] for k in ("X", "E", "Q", "OPEN", "Y"))
NAMES, EXTRA, CPS = list(d["NAMES"]), list(d["EXTRA"]), [int(c) for c in d["CPS"]]
ei = {n: i for i, n in enumerate(EXTRA)}
month = np.array([datetime.fromtimestamp(int(o), ET).strftime("%Y-%m") for o in OPEN])
HAS_Y, Yz = np.isfinite(Y), np.nan_to_num(Y)


def feats(ci):          # r31 feats(): columns in the order of M4["names"]
    x, e = X[:, ci], E[:, ci]
    p1, p2, p3 = e[:, ei["prevz1"]], e[:, ei["prevz2"]], e[:, ei["prevz3"]]
    h45 = (p1 + p2 + p3) / math.sqrt(3)
    bull, bear = (h45 > 0.5).astype(float), (h45 < -0.5).astype(float)
    z, so = x[:, NAMES.index("z")], x[:, NAMES.index("since_open")]
    return np.column_stack([x, p1, p2, p3, e[:, ei["trend30m"]], bull, bear, z * bull, z * bear, so * bull, so * bear])


def fit(Xm, y, lam):    # r31 fit(): L2 logistic regression, Newton steps, intercept not penalised
    Xb = np.column_stack([np.ones(len(Xm)), Xm])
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


assert list(NAMES) + ["prevz1", "prevz2", "prevz3", "trend30m"] == M4["names"][:18], "input order changed"
months = sorted({m for m in month[np.isfinite(Q[:, 2, 0])]})
last = datetime.now(ET).strftime("%Y-%m")
if months[-1] < last:
    months.append(last)                 # current month (trained on everything before it)
out = {"names": M4["names"], "taus": M4["taus"], "lam": LAM,
       "trained_on": "BTC windows from 2025-11 up to the month before each key (walk-forward, r31 method)",
       "months": {}}
P = np.full((len(OPEN), len(CPS)), np.nan)
for m in months:
    tr, te = HAS_Y & (month < m), HAS_Y & (month == m)
    out["months"][m] = {}
    for ci, cp in enumerate(CPS):
        F = feats(ci)
        G = np.isfinite(F).all(1)
        mu, sd = F[tr & G].mean(0), F[tr & G].std(0)
        sd[sd < 1e-9] = 1
        Z = np.nan_to_num((F - mu) / sd)
        w = fit(Z[tr & G], Yz[tr & G], LAM[cp])
        p = 1 / (1 + np.exp(-np.clip(np.column_stack([np.ones(len(Z)), Z]) @ w, -30, 30)))
        P[te & G, ci] = p[te & G]
        out["months"][m][str(cp)] = {"mu": mu.tolist(), "sd": sd.tolist(), "w": w.tolist(), "n_train": int((tr & G).sum())}
    print(f"  {m}: trained on {out['months'][m]['300']['n_train']:,} BTC windows", flush=True)

json.dump(out, open(os.path.join(HERE, "v4_walkforward.json"), "w"))
cache = os.path.join(RESEARCH, "history", "wf_preds_v4_r35.npz")
if os.path.exists(cache):
    P4 = np.load(cache)["P4"]
    n = min(len(P4), len(P))
    both = np.isfinite(P[:n]) & np.isfinite(P4[:n])
    print(f"check vs r35's walk-forward v4: {both.sum():,} predictions, max difference {np.abs(P[:n][both] - P4[:n][both]).max():.1e}, "
          f"present in one only: {(np.isfinite(P[:n]) != np.isfinite(P4[:n])).sum()}")
print("wrote research/alts/v4_walkforward.json")
