#!/usr/bin/env bash
case "${1:-}" in
  ping)
    echo '{"protocol_version":"1.0","supported_tasks":["T4"],"self_trained_rl":false,"preferred_speed_mps":null}'
    exit 0 ;;
esac
set -e
source /opt/ros/humble/setup.bash >&2
[ -f /home/ros/go1_ws/install/setup.bash ] && source /home/ros/go1_ws/install/setup.bash >&2
case "${1:-}" in
  T4) exec python3 /opt/t4/t4_odom_node.py ;;
  *)  echo "Реализовано только T4, получено: ${1:-<пусто>}" >&2; exit 2 ;;
esac
