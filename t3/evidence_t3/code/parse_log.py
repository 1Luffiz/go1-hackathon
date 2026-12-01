#!/usr/bin/env python3
"""Восстанавливает log.csv из консольного вывода train.py (строки вида
'it  2563 | steps   21.00M | return  2140.82 | len 1000.0 | eps   7 | lr 1.5e-05 | std 0.51 | 8.1s').
Использование: python3 parse_log.py runs/<папка>/train_part1.out runs/<папка>/log_from_console.csv"""
import csv
import re
import sys

PAT = re.compile(r"it\s+(\d+)\s*\|\s*steps\s+([\d.]+)M\s*\|\s*return\s+(\S+)\s*\|\s*len\s+(\S+)\s*\|\s*"
                 r"eps\s+(\d+)\s*\|\s*lr\s+(\S+)\s*\|\s*std\s+(\S+)\s*\|\s*([\d.]+)s")


def main():
    src, dst = sys.argv[1], sys.argv[2]
    rows = []
    for line in open(src, encoding="utf-8", errors="replace"):
        m = PAT.search(line)
        if m:
            it, steps, ret, ln, eps, lr, std, sec = m.groups()
            rows.append([int(it), float(steps) * 1e6, ret, ln, int(eps), lr, std, sec])
    with open(dst, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["iter", "steps_approx", "mean_return", "mean_len", "episodes", "lr", "std", "seconds"])
        w.writerows(rows)
    print(f"строк: {len(rows)}; итерации {rows[0][0]}..{rows[-1][0]}" if rows else "ничего не найдено")


if __name__ == "__main__":
    main()
