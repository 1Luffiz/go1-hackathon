#!/usr/bin/env bash
case "${1:-}" in
  ping)
    echo '{"protocol_version":"1.0","supported_tasks":["T5"],"self_trained_rl":false,"preferred_speed_mps":null}'
    exit 0 ;;
esac
set -e
source /opt/ros/humble/setup.bash >&2
[ -f /home/ros/go1_ws/install/setup.bash ] && source /home/ros/go1_ws/install/setup.bash >&2
case "${1:-}" in
  T5) exec ros2 launch /opt/t5/t5_launch.py ;;
  *)  echo "Реализовано только T5, получено: ${1:-<пусто>}" >&2; exit 2 ;;
esac
