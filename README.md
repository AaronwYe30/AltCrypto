# AltCrypto: a KalshiBot for each of ETH, SOL, XRP, DOGE and HYPE

Five paper bots for Kalshi's 15-minute up/down markets, one per coin. Each works like KalshiBot does for BTC:
- **Models:** its own **v1** (the coin's latest ~4,000 windows, about 6 weeks) and its own **v4** (from the coin's first data up to where v1 starts). It bets on their average, the **hybrid**.
- **Money:** its own paper bankroll.
- **Files:** its own CSV, spreadsheet and log.

**PAPER ONLY.** The bots read Kalshi's prices and never send an order.

**Separate from KalshiBot.** Nothing here imports, reads or writes anything of KalshiBot (the BTC bot), its data or its model files. The pieces it needs were copied into `common.py` on 2026-12-09 and are frozen there:
- Kalshi signing
- the betting rules
- the v1/v4 inputs and training settings

`live.py` is a copy of KalshiBot's WebSocket feed, with the coin's index id as a parameter.

## Setup (once)
```
cd ~/Documents/Projects/AltCrypto
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
`.env` holds `KALSHI_PROD_KEY_ID` and `KALSHI_PROD_PRIVATE_KEY_PATH` (a read-only use of the same key as KalshiBot). It is gitignored.

## Daily use (venv active, from this folder)
| what | command |
|---|---|
| Top up the data and retrain every coin's v1 + v4 (do this before the first launch) | `caffeinate -i python train.py` |
| Start all five bots in the background (asks for the paper bankroll) | `bash run_all.sh` |
| One-screen summary: bets, bankroll, test progress | `python status.py` |
| Watch one bot | `tail -f production/XRP/console.log` |
| Stop all five | `bash stop_all.sh` |
| Run one coin in this terminal instead | `python altbot.py --coin XRP` |
| Honest simulation of the past 2 weeks (models refitted before the period) | `python sim.py` |

## What each bot does every 15 minutes
1. **Live data.** It follows the coin's Kalshi market and its 1-second CF Benchmarks index (ETHUSD_RTI, SOLUSD_RTI, …) over Kalshi's WebSocket. At startup it backfills 3 hours of index history.
2. **Checks at 0:05, 1:00, 5:00 and 10:00.** It computes the 24 inputs with the same code that builds the training data. Then it gets v1, v4 and the hybrid, and blends them 50/50 with Kalshi's mid.
3. **Paper bet** at the first check where the bot's rules find an edge:
   - at least 2¢ after fee plus 1¢ slippage
   - no bet within 0.02% of the target
   - a two-sided quote
   - one bet per window, at most 10% of cash
   - Kelly switch: half-Kelly at 5:00, quarter-Kelly elsewhere

   `--losing-brake` turns on the 14-day brake.
4. **Settlement** comes from Kalshi's official result.

**Files**, in `production/<COIN>/` (gitignored):
- `predictions.csv`: one row per check.
- `predictions.xlsx`: green = right, red = wrong. Sheets: Checks and Bets.
- `bot_log.txt` and `console.log`.

Each launch is a new session with its own starting bankroll; earlier sessions stay in the files.

## The test (HYPOTHESES.md, H-ALT1)
A coin passes after **150 settled paper bets** only if both hold:
- it averages at least **+2¢ per contract** after fees;
- its final probability beats Kalshi's own price on log loss.

`python status.py` shows progress. Retraining or changing the rules starts a new count, so leave the models alone during the test. No real money on a coin before it passes.

## How it was checked (2026-12-10)
- **Feeding history through the bot:** Nov 25 → Dec 8 index, Kalshi prices and results, with models fitted before Nov 25, gave the same results as `sim.py` on all 5 coins. The probabilities were the same at every check (5,200+ per coin), the bets were identical, and the ending bankrolls matched to the cent.
- **Copied pieces:** the betting rules and fee match KalshiBot's in 20,000 random cases, and the request signing produces valid Kalshi signatures.
- **Results of that 2-week replay ($100 each):**

| coin | ending bankroll |
|---|---|
| DOGE | $130.66 |
| ETH | $97.96 |
| SOL | $85.69 |
| XRP | $78.69 |
| HYPE | $76.90 |

  None clearly beat Kalshi's price, which is why this runs on paper.

## Files
- `common.py`: shared pieces (rules, signing, inputs).
- `live.py`: the WebSocket feed.
- `altbot.py`: the bot.
- `train.py`: datasets and models.
- `download.py`: the data download.
- `sim.py`: honest simulation.
- `status.py`: the summary.
- `run_all.sh` / `stop_all.sh`: start and stop all five bots.
- `models/<COIN>/`: the trained models.
- `data/<COIN>/`: about 1.2 GB, gitignored.
- `reports/`: the training check and the simulation.
- `archive/`: the earlier experiments (a01–a07 scripts, which import the BTC bot and won't run here), their reports, and older models.
