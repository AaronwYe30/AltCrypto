"""AltCrypto: Kalshi's 15-minute ETH, SOL, XRP, DOGE and HYPE markets - the shared pieces.

SELF-CONTAINED ON PURPOSE: nothing in this folder imports, reads or writes anything of KalshiBot (the BTC bot), its
data or its model files. What it needs was copied from KalshiBot on 2026-12-09 and is frozen here, so changing the BTC
bot never changes this project (and the other way round):
  * Kalshi request signing                  (KalshiBot/kalshi_live.py: Signer, load_env)
  * the bot's betting rules and constants   (KalshiBot/kalshi_btc15_bot.py: plan_bet, kalshi_fee, Kelly switch ...)
  * the v1 / v4 inputs and training settings (KalshiBot/research/retrain_models.py: 14 / 24 inputs, L2 per check)
Price scaling: every input is a ratio of prices except `vol`, which is defined here as % volatility (REF_PRICE x the
1-second volatility / the price), so the inputs don't depend on the coin's price level - the live bots and the
training data compute identical numbers. The index is still scaled to about REF_PRICE (training: by the month's
median; bots: by the latest price) so the +$0.005 tie-break in z stays negligible, and the near-the-line rule is a %
of price. No BTC price is used anywhere.
"""
import base64
import gzip
import json
import math
import os
import re
import threading
import time
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")          # data/<COIN>/{markets.jsonl, candles/, index/, done/, feats/}
MODELS = os.path.join(ROOT, "models")      # models/<COIN>/direction_model_v1|v4_<date>.json
REPORTS = os.path.join(ROOT, "reports")
ET, UTC = ZoneInfo("America/New_York"), timezone.utc
SERIES = {"ETH": ("KXETH15M", "ETHUSD_RTI"), "SOL": ("KXSOL15M", "SOLUSD_RTI"), "XRP": ("KXXRP15M", "XRPUSD_RTI"),
          "DOGE": ("KXDOGE15M", "DOGEUSD_RTI"), "HYPE": ("KXHYPE15M", "HYPEUSD_RTI")}
BASE, PREFIX = "https://external-api.kalshi.com/trade-api/v2", "/trade-api/v2"


def coins_from_env():
    want = os.environ.get("COINS", ",".join(SERIES)).upper().split(",")
    return [c for c in SERIES if c in want]


# =============================================================================================== model inputs
NAMES = ["z", "r10", "r30", "r60", "r300", "r900", "r3600", "since_open", "open_gap", "vol_ratio", "vol", "hs", "hc",
         "prev", "prevz1", "prevz2", "prevz3", "trend30m", "h45_bull", "h45_bear", "z_x_bull", "z_x_bear",
         "since_open_x_bull", "since_open_x_bear"]   # v4 uses all 24, v1 the first 14
TAUS = [900, 840, 600, 300]                           # model keys = seconds left at each check
CPS = (5, 60, 300, 600)                               # checks: 0:05, 1:00, 5:00, 10:00 into the window
TAU = {5: "900", 60: "840", 300: "600", 600: "300"}
LAM = {"v1": {"900": 1000, "840": 1000, "600": 100, "300": 1},      # L2 strength per check (KalshiBot's v1 / v4)
       "v4": {"900": 10000, "840": 100, "600": 100, "300": 1}}
N_V1 = 4000                                           # v1 = the most recent 4,000 settled windows (~6 weeks)
V4_FROM = datetime(2025, 11, 1, tzinfo=ET)            # v4 = from here up to where v1's window starts
REF_PRICE = 60_000.0                                  # each month's median price is scaled to this

# =============================================================================================== betting rules
KALSHI_FEE_RATE = 0.07      # taker fee = round_up(0.07 x contracts x price x (1 - price)), per order
PRICE_MARGIN = 0.02         # at least 2c of expected edge per contract after fees
SLIPPAGE = 0.01             # assume the fill is 1c worse than the quoted ask
MAX_BET_FRACTION = 0.10     # never more than 10% of available cash on one bet
KELLY_FRACTION = 0.25       # quarter-Kelly ...
KELLY_BY_CHECK = {300: 0.50}   # ... except half-Kelly at the 5:00 check (the "Kelly switch")
LOSING_BRAKE_DAYS, LOSING_BRAKE_FACTOR = 14, 0.5   # optional brake (off by default, as in KalshiBot since 2026-12-09)
MARKET_WEIGHT = 0.5         # the probability bet on = this much Kalshi's mid + the rest the model
NEAR_LINE_FRAC = 12.0 / REF_PRICE   # no bet when the price is within 0.02% of the target ($12 on a $60,000 price)


def kalshi_fee(contracts, price):
    """Kalshi taker fee for one order: round_up(0.07 x C x P x (1 - P)) to the cent."""
    return math.ceil(round(KALSHI_FEE_RATE * contracts * price * (1 - price) * 100, 6)) / 100


def max_price_for(p):
    best = 0.0
    for c in range(1, 100):
        price = c / 100
        if p - price - KALSHI_FEE_RATE * price * (1 - price) >= PRICE_MARGIN:
            best = price
    return best


def plan_bet(p_up, yes_ask, no_ask, available, fraction=None):
    """Kelly-sized bet on whichever side has positive edge after fees (KalshiBot's plan_bet, unchanged)."""
    fraction = KELLY_FRACTION if fraction is None else fraction
    best = None
    for side, p, price in (("YES", p_up, yes_ask), ("NO", 1 - p_up, no_ask)):
        if not price or price <= 0 or price >= 1:
            continue
        ask = price
        price = min(round(ask + SLIPPAGE, 4), 0.99)
        cost_pc = price + KALSHI_FEE_RATE * price * (1 - price)
        if p - cost_pc < PRICE_MARGIN:
            continue
        kelly = (p - cost_pc) / (1 - cost_pc)
        stake = min(fraction * kelly, MAX_BET_FRACTION) * available
        n = int(stake // cost_pc)
        if n >= 1 and (best is None or kelly > best[4]):
            best = (side, price, n, max_price_for(p), kelly, ask)
    if not best:
        return None
    side, price, n, maxp, _, ask = best
    fee = kalshi_fee(n, price)
    return {"bet_side": side, "bet_ask": ask, "bet_price": price, "bet_contracts": n, "bet_max_price": maxp,
            "bet_cost": round(n * price, 2), "bet_fee": fee}


# =============================================================================================== Kalshi key + requests
class KeyFileError(ValueError):
    pass


class Signer:
    """Kalshi request signing: message = timestamp_ms + METHOD + path; RSA-PSS/SHA-256 or Ed25519. Key held in memory."""

    def __init__(self, key_id, key_path):
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric import ed25519, rsa
        if not key_id:
            raise KeyFileError("empty key id")
        data = Path(key_path).expanduser().read_bytes()
        if data.lstrip().startswith(b"{\\rtf"):
            raise KeyFileError(f"{key_path} is an RTF file, not a plain-text PEM key")
        try:
            key = serialization.load_pem_private_key(data, password=None)
        except (ValueError, TypeError):
            raise KeyFileError(f"{key_path} is not a readable unencrypted PEM private key") from None
        if isinstance(key, rsa.RSAPrivateKey):
            self.kind = "rsa"
        elif isinstance(key, ed25519.Ed25519PrivateKey):
            self.kind = "ed25519"
        else:
            raise KeyFileError("unsupported key type (need RSA or Ed25519)")
        self._key, self.key_id = key, key_id

    def __repr__(self):
        return f"Signer(kind={self.kind}, key_id=...{self.key_id[-4:]})"

    def headers(self, method, path):
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import padding
        ts = str(int(time.time() * 1000))
        msg = (ts + method.upper() + path.split("?", 1)[0]).encode()
        sig = (self._key.sign(msg, padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.DIGEST_LENGTH),
                              hashes.SHA256()) if self.kind == "rsa" else self._key.sign(msg))
        return {"KALSHI-ACCESS-KEY": self.key_id, "KALSHI-ACCESS-SIGNATURE": base64.b64encode(sig).decode(),
                "KALSHI-ACCESS-TIMESTAMP": ts}


def load_env(path):
    out = {}
    if os.path.exists(path):
        for ln in open(path).read().splitlines():
            ln = ln.strip()
            if ln and not ln.startswith("#") and "=" in ln:
                k, v = ln.split("=", 1)
                out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def signer_from_config():
    """(Signer or None, message) from KALSHI_PROD_KEY_ID / KALSHI_PROD_PRIVATE_KEY_PATH in AltCrypto/.env."""
    env = load_env(os.path.join(ROOT, ".env"))
    key_id = os.environ.get("KALSHI_PROD_KEY_ID") or env.get("KALSHI_PROD_KEY_ID", "")
    key_path = os.environ.get("KALSHI_PROD_PRIVATE_KEY_PATH") or env.get("KALSHI_PROD_PRIVATE_KEY_PATH", "")
    if not key_id or not key_path:
        return None, "no Kalshi key (KALSHI_PROD_KEY_ID / KALSHI_PROD_PRIVATE_KEY_PATH in AltCrypto/.env)"
    try:
        s = Signer(key_id, key_path)
        return s, f"Kalshi key loaded ({s!r})"
    except FileNotFoundError:
        return None, "Kalshi key file not found at KALSHI_PROD_PRIVATE_KEY_PATH"
    except (KeyFileError, ImportError) as e:
        return None, f"Kalshi key not usable: {e}"


class Tokens:
    """Shared read-token budget (Kalshi Basic tier: 200/s; most reads 10 tokens, the CF Benchmarks passthrough 50)."""

    def __init__(self, rate):
        self.rate, self.lock, self.next = rate, threading.Lock(), 0.0

    def wait(self, cost):
        with self.lock:
            now = time.time()
            t = max(now, self.next)
            self.next = t + cost / self.rate
        if t > now:
            time.sleep(t - now)


RATE = float(os.environ.get("RATE", "100"))
BUCKET = Tokens(RATE)
NOT_FOUND = {"_404": True}
FAILED, STATS = [], {"429": 0}
_http = threading.local()
API = {"signer": None}


def get(path, params, auth=False, cost=10, quiet=False):
    """JSON on 200, NOT_FOUND on 404, None on any other failure (the item is retried on the next run)."""
    import requests
    if not hasattr(_http, "s"):
        _http.s = requests.Session()
    for attempt in range(8):
        BUCKET.wait(cost)
        h = API["signer"].headers("GET", PREFIX + path) if auth else {}
        try:
            r = _http.s.get(BASE + path, params=params, headers=h, timeout=60)
        except Exception:
            time.sleep(2 * (attempt + 1))
            continue
        if r.status_code == 429:
            STATS["429"] += 1
            BUCKET.wait(cost * 10)
            time.sleep(1 + attempt)
            continue
        if r.status_code >= 500:
            time.sleep(2 * (attempt + 1))
            continue
        if r.status_code == 404:
            return NOT_FOUND
        if r.status_code >= 400:
            if not quiet:
                FAILED.append(f"HTTP {r.status_code} {path}: {r.text[:120]}")
            return None
        return r.json() if r.text else {}
    if not quiet:
        FAILED.append(f"gave up on {path}")
    return None


# =============================================================================================== time helpers
def ts(s):
    return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp())


def parse_iso(s):
    m = re.match(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)", s or "")
    return int(datetime.fromisoformat(m.group(1) + "+00:00").timestamp()) if m else None


def month_of(o):
    return datetime.fromtimestamp(o, ET).strftime("%Y-%m")


def month_bounds(mo):
    y, m = map(int, mo.split("-"))
    return datetime(y, m, 1, tzinfo=ET), datetime(y + (m == 12), 1 if m == 12 else m + 1, 1, tzinfo=ET)


def when(t):
    return datetime.fromtimestamp(int(t), ET).strftime("%Y-%m-%d %H:%M")


def index_day_final(fn, day):
    """A day's index file is final once it was written after the day ended (+30 min)."""
    return os.path.exists(fn) and os.path.getmtime(fn) > (day + timedelta(days=1, minutes=30)).timestamp()


# =============================================================================================== Kalshi prices
def load_quotes(paths):
    """ticker -> {candle end (unix s): (bid open, ask open, bid close, ask close)} from 1-minute candlestick files."""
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
    """Kalshi's YES bid/ask at a check: at 0:05 the first minute's opening quote, otherwise the latest close."""
    d = Q.get(tk) or {}
    if cp == 5:
        q = d.get(o + 60)
        return (q[0], q[1]) if q else (math.nan, math.nan)
    ends = [e for e in d if o < e <= o + cp]
    if not ends:
        return (math.nan, math.nan)
    q = d[max(ends)]
    return q[2], q[3]


# =============================================================================================== 1-second index + inputs
class Index:
    """1-second CF Benchmarks index for a span of UTC days (data/<COIN>/index/YYYY-MM-DD.csv.gz), scaled by a constant."""

    def __init__(self, idir, d0, d1):
        self.T0 = int(d0.timestamp())
        self.N = int((d1 - d0).total_seconds())
        V = np.full(self.N, np.nan)
        day = d0
        while day < d1:
            fn = os.path.join(idir, f"{day:%Y-%m-%d}.csv.gz")
            if os.path.exists(fn):
                with gzip.open(fn, "rt") as f, warnings.catch_warnings():
                    warnings.simplefilter("ignore")          # an empty day (no index yet) is fine
                    next(f)
                    a = np.loadtxt(f, delimiter=",", ndmin=2)
                if len(a):
                    i = (a[:, 0] // 1000).astype(np.int64) - self.T0
                    ok = (i >= 0) & (i < self.N)
                    V[i[ok]] = a[ok, 1]
            day += timedelta(days=1)
        self.raw = V
        self.scale(1.0)

    @classmethod
    def from_points(cls, points, end_s=None):
        """Index over live (second_ms, value) points - the bots use this, so live inputs are computed by exactly the
        same code as the training data. Covers the first point's second up to end_s (default: the last point)."""
        self = cls.__new__(cls)
        t = np.array([p[0] for p in points], np.int64) // 1000
        v = np.array([p[1] for p in points], float)
        self.T0 = int(t[0])
        self.N = int((end_s if end_s is not None else t[-1]) - self.T0 + 1)
        V = np.full(self.N, np.nan)
        ok = (t - self.T0 >= 0) & (t - self.T0 < self.N)
        V[t[ok] - self.T0] = v[ok]
        self.raw = V
        self.scale(1.0)
        return self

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
        seg = self.raw[a:b]
        return float(np.nanmedian(seg)) if np.isfinite(seg).any() else math.nan

    def val(self, t):
        i = t - self.T0
        if i < 0 or i >= self.N:
            return math.nan
        j = self.LAST[i]
        return self.V[j] if j >= 0 else math.nan

    def avg60(self, t_end):
        """Kalshi's rule: the 60-second average ending at t_end (target at the open, result at the close)."""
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

    def features(self, t, strike, close, prev, k_prev):
        """The 24 inputs (NAMES order) at time t, and the index value used - or None if the data isn't there."""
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
        tau_m = min(TAUS, key=lambda x: abs(x - secs_left))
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
        f["vol"] = math.log(REF_PRICE * s15 / S)     # % volatility: the same whatever the price scale (live = training)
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
        return [f[n] for n in NAMES], S
