#!/usr/bin/env bash
# Контракт T1: ping печатает в stdout ровно один JSON и завершается с кодом 0 быстро.
case "${1:-}" in
  ping)
    if [ -r /opt/t3/ping.json ]; then cat /opt/t3/ping.json
    else echo '{"protocol_version":"1.0","supported_tasks":["T2"],"self_trained_rl":false,"preferred_speed_mps":null}'; fi
    exit 0 ;;
esac
set -e
source /opt/ros/humble/setup.bash >&2
[ -f /home/ros/go1_ws/install/setup.bash ] && source /home/ros/go1_ws/install/setup.bash >&2
case "${1:-}" in
  T2) exec python3 /opt/t2/safety_block.py ;;
  T3)
    # Safety Block с шагом 4,5 градуса (лимит ТЗ 5) и узел политики; падает один, останавливается всё
    python3 /opt/t2/safety_block.py --ros-args -p max_step_deg:=4.5 &
    SB=$!
    python3 /opt/t3/policy_node.py &
    PN=$!
    trap 'kill $SB $PN 2>/dev/null; exit 0' TERM INT
    wait -n
    code=$?
    kill $SB $PN 2>/dev/null
    exit $code ;;
  *)  echo "Реализованы только T2 и T3, получено: ${1:-<пусто>}" >&2; exit 2 ;;
esac
