#!/bin/bash
# Start the five AltCrypto paper bots (ETH, SOL, XRP, DOGE, HYPE) in the background - one bot per coin, each with
# its own models, bankroll and files in production/<COIN>/. PAPER ONLY: no orders are ever sent.
#   bash run_all.sh            (asks for the starting paper bankroll for each coin)
#   BANKROLL=100 bash run_all.sh          COINS="XRP DOGE" bash run_all.sh
# Watch one:  tail -f production/XRP/console.log      Summary:  python status.py      Stop all:  bash stop_all.sh
cd "$(dirname "$0")" || exit 1
source .venv/bin/activate || { echo "Create the venv first (see README)"; exit 1; }
python -c "import numpy, websockets, cryptography, requests" 2>/dev/null \
  || { echo "The venv is missing packages - run: pip install -r requirements.txt"; exit 1; }
B=${BANKROLL:-}
while true; do
  [ -z "$B" ] && { read -r -p "Starting paper bankroll for EACH coin [\$100]: " B; B=${B:-100}; }
  B=${B//[\$,]/}
  if [[ "$B" =~ ^[0-9]+([.][0-9]+)?$ ]] && awk "BEGIN{exit !($B > 0)}"; then break; fi
  echo "\"$B\" isn't a dollar amount - type a number like 100 or 250.50 (or just press Enter for \$100)"
  B=""
done
echo "Paper bankroll: \$$B per coin"
started=""
for c in ${COINS:-ETH SOL XRP DOGE HYPE}; do
  mkdir -p "production/$c"
  if [ -f "production/$c/bot.pid" ] && kill -0 "$(cat "production/$c/bot.pid")" 2>/dev/null; then
    echo "$c bot is already running (pid $(cat "production/$c/bot.pid")) - skipped"; continue
  fi
  nohup python altbot.py --coin "$c" --bankroll "$B" >> "production/$c/console.log" 2>&1 &
  PID=$!
  echo "$PID" > "production/$c/bot.pid"
  caffeinate -i -w "$PID" &            # keep the Mac awake while this bot runs
  echo "$c bot starting (pid $PID) - log: production/$c/console.log"
  started="$started $c"
  sleep 2                              # stagger the startup history downloads
done
[ -n "$started" ] && sleep 8           # then make sure each bot is still alive
ok=1
for c in $started; do
  if kill -0 "$(cat "production/$c/bot.pid")" 2>/dev/null; then
    echo "  $c: running"
  else
    ok=0; echo "  $c: FAILED to start - last lines of production/$c/console.log:"; tail -3 "production/$c/console.log" | sed 's/^/      /'
  fi
done
[ "$ok" = 1 ] && echo "All started. Summary: python status.py    Watch: tail -f production/XRP/console.log    Stop: bash stop_all.sh"
