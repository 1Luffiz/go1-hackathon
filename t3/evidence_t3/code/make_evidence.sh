#!/usr/bin/env bash
# Собирает пакет доказательств самостоятельного обучения (T3, п. 5.4 ТЗ).
# Использование: bash make_evidence.sh runs/<папка> [выходная_папка] [файл_с_примечаниями.txt]
set -uo pipefail
RUN="${1:?укажите папку запуска, например runs/20261121_001149}"
OUT="${2:-evidence_t3}"
NOTES="${3:-}"
cd "$(dirname "$0")"
for f in "$RUN/policy_snapshot_v1.npz" "$RUN/ckpt_snapshot_v1.pt" "$RUN/config.json" "$RUN/train_part1.out"; do
  [ -f "$f" ] || { echo "нет файла $f" >&2; exit 1; }
done
rm -rf "$OUT"; mkdir -p "$OUT"/{weights,config,logs,code}
cp "$RUN/policy_snapshot_v1.npz" "$OUT/weights/policy_v1.npz"
cp "$RUN/ckpt_snapshot_v1.pt" "$OUT/weights/ckpt_v1.pt"
cp "$RUN/config.json" "$OUT/config/config.json"
tr -d '\000' < "$RUN/train_part1.out" > "$OUT/logs/train_console.out"
python3 parse_log.py "$OUT/logs/train_console.out" "$OUT/logs/train_log_from_console.csv" || exit 1
if [ -f "$RUN/log.csv" ]; then
  tr -d '\000' < "$RUN/log.csv" | awk -F, 'NR==1 || NF==9' > "$OUT/logs/train_log.csv"
else
  cp "$OUT/logs/train_log_from_console.csv" "$OUT/logs/train_log.csv"
fi
mkdir -p "$OUT/weights/intermediate"; cp "$RUN"/policy_it*.npz "$OUT/weights/intermediate/" 2>/dev/null || true
python3 plot_curve.py "$OUT/logs/train_log.csv" "$OUT/logs/learning_curve.png" || echo "график пропущен"
{ date; uname -a; python3 --version; echo "ядер: $(nproc)"; free -h | head -2
  pip freeze 2>/dev/null | grep -iE '^(mujoco|numpy|torch|matplotlib)==' || true; } > "$OUT/config/environment.txt"
cp go1_env.py train.py obs_utils.py policy_numpy.py eval_policy.py parse_log.py bench_env.py view_policy.py \
   plot_curve.py build_evidence_readme.py make_evidence.sh "$OUT/code/"
for e in "$RUN"/../../eval_*.txt eval_*.txt; do [ -f "$e" ] && cp "$e" "$OUT/logs/" ; done 2>/dev/null
SHA_W="$(sha256sum "$OUT/weights/policy_v1.npz" | cut -d' ' -f1)"
SHA_IMG="-"
[ -f "$HOME/t2_safety/t3/policy.npz" ] && SHA_IMG="$(sha256sum "$HOME/t2_safety/t3/policy.npz" | cut -d' ' -f1)"
python3 build_evidence_readme.py "$OUT" "$OUT/config/config.json" "$OUT/logs/train_log.csv" "$SHA_W" "$SHA_IMG" ${NOTES:+"$NOTES"} || exit 1
( cd "$OUT" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS )
echo "хеш весов: $SHA_W"; echo "хеш весов в образе: $SHA_IMG"
if command -v zip >/dev/null 2>&1; then zip -qr "$OUT.zip" "$OUT" && echo "архив: $OUT.zip"; else tar czf "$OUT.tgz" "$OUT" && echo "архив: $OUT.tgz"; fi
echo "готово: $OUT"; find "$OUT" -type f | sort
