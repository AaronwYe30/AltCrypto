#!/bin/bash
# Stop the AltCrypto paper bots. Each saves its files and writes a summary to production/<COIN>/console.log.
#   bash stop_all.sh            COINS="XRP" bash stop_all.sh
# Uses SIGTERM: bots started in the background by run_all.sh ignore Ctrl-C's SIGINT.
cd "$(dirname "$0")" || exit 1
for c in ${COINS:-ETH SOL XRP DOGE HYPE}; do
  f="production/$c/bot.pid"
  if [ -f "$f" ] && kill -0 "$(cat "$f")" 2>/dev/null; then
    kill -TERM "$(cat "$f")" && echo "$c bot stopping (pid $(cat "$f"))"
  else
    echo "$c bot not running"
  fi
done
sleep 3
for c in ${COINS:-ETH SOL XRP DOGE HYPE}; do
  f="production/$c/bot.pid"
  if [ -f "$f" ] && kill -0 "$(cat "$f")" 2>/dev/null; then
    echo "  $c: still running - try again in a few seconds, or: kill -9 $(cat "$f")"
  fi
done
