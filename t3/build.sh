#!/usr/bin/env bash
# Сборка образа t2-safety. SIM_REPO: путь к клону публичного симулятора.
set -euo pipefail
cd "$(dirname "$0")"
SIM_REPO="${SIM_REPO:-$HOME/go1-simulator-public}"
EXPECTED=d5a7466784c8e72fd174cc7fa5a92754a1a0a6d458a1dec79e7ca0abc9525c4a

rm -rf unitree_go1
cp -r "$SIM_REPO/models/mujoco/unitree_go1" ./unitree_go1
ACTUAL=$(sha256sum unitree_go1/go1.xml | cut -d' ' -f1)
[ "$ACTUAL" = "$EXPECTED" ] || { echo "SHA-256 go1.xml не совпал: $ACTUAL" >&2; exit 1; }

docker build ${SIM_IMAGE:+--build-arg SIM_IMAGE="$SIM_IMAGE"} -t "${IMAGE_TAG:-t3-safety}" .
