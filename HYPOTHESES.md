# Pre-registered tests

## H-ALT1: do the coin bots beat Kalshi on paper? (registered 2026-12-10, before any live paper bet)
- **What runs:** `altbot.py`, one bot per coin (ETH, SOL, XRP, DOGE, HYPE). Each uses its own v1 + v4 hybrid from `models/<COIN>/` (`train.py`, feature version 3) with the rules in `common.py`:
  - final probability = 50/50 Kalshi's mid and the hybrid
  - at least 2¢ of edge after fee plus 1¢ slippage
  - no bet within 0.02% of the target
  - one bet per window, at most 10% of cash
  - Kelly switch on, losing brake off
- **Paper only.** No orders.
- **Count:** settled paper bets per coin in `production/<COIN>/predictions.csv`, from the first launch on.
- **Verdict per coin at 150 settled bets:** PASS only if both conditions hold:
  1. the average result per contract (1 if won, minus price and fee) is at least **+2.0¢**;
  2. the bot's final probability has a **lower log loss than Kalshi's own price** on the 1:00 / 5:00 / 10:00 checks.

  Otherwise FAIL. `python status.py` shows progress and the verdict.
- **Rules during the test:** don't change the rules or retrain mid-test. A retrain or rule change starts a new count (note it below with the date). No real money on a coin before it passes.

### Log
- 2026-12-10: registered. Models: `models/<COIN>/direction_model_v1|v4_<date>.json` from `train.py` (v1 = the latest 4,000 windows, v4 = the coin's first data → v1's start).
