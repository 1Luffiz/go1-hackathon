#!/usr/bin/env bash
# Серия эпизодов T3 с пересозданием обоих контейнеров (как у организаторов).
# Использование: SIM_IMAGE=... bash run_t3_episodes.sh <эпизодов> <скорость> <образ_участника>
set -u
N="${1:-10}"; SPEED="${2:-0.35}"; IMG="${3:-t3-safety}"
REPO="${REPO:-$HOME/go1-simulator-public}"
JUDGE="$(cd "$(dirname "$0")" && pwd)/judge_t3.py"
: "${SIM_IMAGE:?задайте SIM_IMAGE}"
cd "$REPO" || exit 1
ok=0
for i in $(seq 1 "$N"); do
  LOG="$(mktemp)"
  python3 run_local.py --task T3 --sim-image "$SIM_IMAGE" --participant-image "$IMG" --headless --logs >"$LOG" 2>&1 &
  PID=$!
  for _ in $(seq 1 180); do grep -q "Pair started" "$LOG" && break; sleep 1; done
  P="$(grep -o 'Participant=[^ ]*' "$LOG" | head -1 | cut -d= -f2)"
  if [ -z "$P" ]; then echo "эпизод $i: пара не запустилась (лог $LOG)"; kill "$PID" 2>/dev/null; continue; fi
  sleep 3
  docker cp "$JUDGE" "$P:/tmp/judge_t3.py" >/dev/null
  OUT="$(docker exec "$P" bash -c "source /opt/ros/humble/setup.bash; source /home/ros/go1_ws/install/setup.bash; python3 /tmp/judge_t3.py --speed $SPEED" 2>&1 | grep RESULT)"
  echo "эпизод $i: ${OUT:-нет результата (лог $LOG)}"
  echo "$OUT" | grep -q '"success": true' && ok=$((ok + 1))
  docker rm -f "$P" "${P%-participant}-sim" >/dev/null 2>&1
  kill "$PID" 2>/dev/null; wait "$PID" 2>/dev/null
done
echo "успешных эпизодов: $ok из $N (скорость $SPEED м/с)"
