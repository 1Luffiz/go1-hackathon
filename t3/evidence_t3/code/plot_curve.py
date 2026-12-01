#!/usr/bin/env python3
"""График обучения из CSV (parse_log.py). python3 plot_curve.py log.csv curve.png"""
import csv
import sys

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit("matplotlib не установлен: pip install matplotlib")

rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["mean_return"] not in ("nan", "")]
steps = [float(r.get("steps") or r["steps_approx"]) / 1e6 for r in rows]
ret = [float(r["mean_return"]) for r in rows]
ln = [float(r["mean_len"]) for r in rows]
fig, ax = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
ax[0].plot(steps, ret)
ax[0].set_ylabel("средняя награда за эпизод")
ax[0].grid(True)
ax[1].plot(steps, ln)
ax[1].set_ylabel("длина эпизода (шагов)")
ax[1].set_xlabel("шагов обучения, млн")
ax[1].grid(True)
fig.suptitle("Обучение политики ходьбы Go1 (PPO, с нуля)")
fig.tight_layout()
fig.savefig(sys.argv[2], dpi=120)
print("график:", sys.argv[2])
