#!/usr/bin/env python3
"""Пишет README_TRAINING.md в пакет доказательств. Числа берутся из журнала и конфигурации.
python3 build_evidence_readme.py <пакет> <config.json> <log.csv> <sha_весов> <sha_в_образе_или_->"""
import csv
import json
import sys

pkg, cfg_path, csv_path, sha_w, sha_img = sys.argv[1:6]
cfg = json.load(open(cfg_path))
rows = list(csv.DictReader(open(csv_path)))
good = [r for r in rows if r["mean_return"] not in ("nan", "")]
last = good[-50:]
first_it, last_it = rows[0]["iter"], rows[-1]["iter"]
steps_m = float(rows[-1].get("steps") or rows[-1]["steps_approx"]) / 1e6
mret = sum(float(r["mean_return"]) for r in last) / max(1, len(last))
mlen = sum(float(r["mean_len"]) for r in last) / max(1, len(last))
first_ret = float(good[0]["mean_return"]) if good else float("nan")
secs = sum(float(r["seconds"]) for r in rows if r.get("seconds"))
rate = steps_m * 1e6 / secs if secs else float("nan")
import os
import re


def last_result(name):
    p = os.path.join(pkg, "logs", name)
    if not os.path.exists(p):
        return "файл не приложен"
    m = None
    for line in open(p, encoding="utf-8", errors="replace"):
        mm = re.search(r"успешных эпизодов: (\d+) из (\d+)", line)
        if mm:
            m = mm
    return f"{m.group(1)} из {m.group(2)} успешных (`{name}`)" if m else f"см. `{name}`"


def progress():
    p = os.path.join(pkg, "logs", "eval_progress.txt")
    if not os.path.exists(p):
        return "файл не приложен"
    res, cur = [], None
    for line in open(p, encoding="utf-8", errors="replace"):
        m = re.match(r"== policy_it(\d+)", line)
        if m:
            cur = m.group(1)
        mm = re.search(r"успешных эпизодов: (\d+) из (\d+)", line)
        if mm and cur:
            res.append(f"итерация {cur}: {mm.group(1)} из {mm.group(2)}")
            cur = None
    return "; ".join(res) if res else "см. `eval_progress.txt`"


img = ("совпадает с весами, встроенными в Docker-образ решения" if sha_img == sha_w
       else "хеш весов в Docker-образе: " + sha_img) if sha_img != "-" else "хеш весов образа не проверялся"

text = """# Подтверждение самостоятельного обучения RL-политики (T3)

Политика ходьбы Unitree Go1 обучена командой с нуля (случайная инициализация, без готовых весов и без дообучения
чужих политик). Алгоритм обучения PPO реализован в `code/train.py` на PyTorch (без сторонних библиотек обучения с подкреплением), среда обучения
(`code/go1_env.py`) воспроизводит закон управления публичного симулятора. Для передачи в симулятор политика
экспортирована в numpy-формат (`weights/policy_v1.npz`), в Docker-образе используется только numpy.

## Состав пакета

| Путь | Содержимое |
|---|---|
| `weights/policy_v1.npz` | веса актора и статистика нормализации наблюдений (развёрнутая политика) |
| `weights/ckpt_v1.pt` | полная контрольная точка PyTorch (актор, критик, оптимизатор, итерация) |
| `config/config.json` | конфигурация запуска обучения (аргументы и гиперпараметры, записаны `train.py` при старте) |
| `config/environment.txt` | версии Python, MuJoCo, NumPy, PyTorch, характеристики машины |
| `logs/train_log.csv` | журнал, который писал `train.py` (итерация, шаги, награда, длина эпизода, число эпизодов, скорость обучения, std, KL, секунды); очищен от нулевых байтов в конце файла |
| `logs/train_console.out` | консольный вывод того же запуска (независимый дубликат, одна строка на итерацию) |
| `logs/train_log_from_console.csv` | консольный вывод в табличном виде (разобран `code/parse_log.py`) |
| `weights/intermediate/policy_it*.npz` | веса политики через каждые 200 итераций обучения |
| `logs/learning_curve.png` | график награды и длины эпизода |
| `logs/eval_*.txt` | результаты проверки политики |
| `code/` | исходный код среды, обучения, проверки |
| `SHA256SUMS` | контрольные суммы всех файлов пакета |

Контрольная сумма SHA-256 весов `weights/policy_v1.npz`: `%(sha_w)s` (%(img)s).

## Данные из журнала обучения

- Итерации %(first_it)s .. %(last_it)s, всего около %(steps_m).1f млн шагов политики (по 8192 шага на итерацию).
- Средняя награда за эпизод: %(first_ret).0f в первой записи с завершёнными эпизодами, %(mret).0f в среднем за последние 50 таких записей;
  средняя длина этих эпизодов %(mlen).0f из 1000 возможных шагов.
- Вычисления только на CPU: 4 процесса-воркера по 16 сред (64 среды), в среднем около %(rate).0f шагов политики в секунду (по суммарному времени итераций из журнала).

## Метод

**Среда.** MuJoCo 3.3.7, модель Unitree Go1 из MuJoCo Menagerie (`scene.xml`), шаг физики 2 мс. Встроенные приводы выключены, момент
считается как в симуляторе: `tau = clip(kp*(q_des - q) - kd*dq)`, kp = 25, kd = 0,5, пределы 23,7 Н·м (hip, thigh) и 35,55 Н·м (calf).
Политика работает на 50 Гц (10 шагов физики на шаг политики). В среде эмулируются блок безопасности (шаг цели не более 4,5 градуса
за 10 мс) и задержка команд 4-18 мс.

**Наблюдения (47).** Угловая скорость корпуса (3), проекция силы тяжести в системе корпуса (3), команда скорости vx, vy, wz (3),
отклонения суставов от нейтральной позы (12), скорости суставов (12), предыдущее действие (12), sin и cos фазы шага (2).
Линейная скорость корпуса и силы стоп не используются (в официальной проверке недоступны).

**Действия (12).** `q_des = q_нейтр + 0,25 * a`, нейтральная поза: hip 0, thigh 0,9, calf -1,8 (для каждой ноги).

**Награда.** Слежение за линейной скоростью `1,5*exp(-|v_cmd - v|^2 / 0,15)` и угловой `0,5*exp(-(wz_cmd - wz)^2 / 0,25)`;
штрафы: вертикальная скорость, крен и тангаж (угловые скорости и наклон), момент, изменение действия, высота корпуса относительно 0,27 м,
отклонение hip и позы от нейтральной; награда за время полёта стопы (цель 0,2 с) и за соответствие ритму рыси
(диагональные пары, частота 2 Гц, доля опоры 0,6) при ненулевой команде. Завершение эпизода: высота корпуса < 0,18 м
или наклон более 41 градуса. Длина эпизода 1000 шагов (20 с) с учётом усечения по времени.

**Команды при обучении.** vx равномерно 0,15-0,55 м/с (в 10%% эпизодов 0), vy до ±0,1 и wz до ±0,4 с вероятностью 0,5,
смена команды каждые 150-300 шагов.

**Рандомизация.** Трение (масштаб 0,5-1,25), масса корпуса (±1 кг), демпфирование суставов (0,7-1,3), сухое трение (0,5-1,5),
коэффициенты kp и kd (0,85-1,15), задержка команды, начальные углы суставов (±0,05 рад), шум наблюдений (гироскоп 0,05,
гравитация 0,02, положения 0,01, скорости 0,2), боковые толчки до 0,3 м/с каждые 200 шагов.

**Алгоритм.** PPO, отдельные сети актора и критика (MLP 256-128-64, ELU, ортогональная инициализация), гауссова политика
с обучаемым стандартным отклонением (начальное 0,7), нормализация наблюдений (скользящее среднее и дисперсия, ограничение ±10),
gamma 0,99, lambda 0,95, ограничение 0,2, 5 эпох, 4 мини-батча, адаптивная скорость обучения по KL (целевое 0,01),
коэффициент энтропии 0,005, ограничение градиента 1,0. Выборка за итерацию: 64 среды по 128 шагов.

## Результаты проверки

Подробные выводы в `logs/eval_*.txt`. Критерий (по ТЗ): 3 м вперёд за 90 с симуляционного времени без падения
(высота < 0,16 м, крен или тангаж > 50 градусов дольше 0,5 с).

| Проверка | Условия | Результат |
|---|---|---|
| среда обучения, без рандомизации | 0,35 м/с | %(r_clean)s |
| среда обучения, с рандомизацией | 0,35 м/с | %(r_035)s |
| среда обучения, с рандомизацией | 0,2 м/с | %(r_020)s |
| среда обучения, с рандомизацией | 0,5 м/с | %(r_050)s |
| реальный симулятор через ROS 2 с блоком безопасности (отдельные запуски пары контейнеров) | 0,35 м/с | %(r_real)s |
| динамика обучения: сохранённые веса, рандомизация, 8 эпизодов, 0,35 м/с | см. `eval_progress.txt` | %(r_prog)s |

## Воспроизведение

    python3 -m venv ~/rl && source ~/rl/bin/activate
    pip install "mujoco==3.3.7" numpy torch --index-url https://download.pytorch.org/whl/cpu   # см. config/environment.txt
    # путь к scene.xml задаётся аргументом --scene (по умолчанию ~/go1-simulator-public/models/mujoco/unitree_go1/scene.xml)
    cd code && python3 train.py --seed %(seed)s
    python3 eval_policy.py ../weights/policy_v1.npz --speed 0.35 --episodes 16 --randomize

Результат зависит от версий библиотек, количества потоков и порядка выполнения асинхронных рабочих процессов, поэтому точное повторение кривой не гарантируется.

## Примечания о журналах

%(notes)s
"""
notes = open(sys.argv[6]).read().strip() if len(sys.argv) > 6 else "(нет)"
vals = dict(sha_w=sha_w, img=img, first_it=first_it, last_it=last_it, steps_m=steps_m, first_ret=first_ret,
            mret=mret, mlen=mlen, rate=rate, r_clean=last_result('eval_clean.txt'), r_035=last_result('eval_random_035.txt'), r_020=last_result('eval_random_020.txt'), r_050=last_result('eval_random_050.txt'), r_real=last_result('eval_real_sim.txt'), r_prog=progress(), seed=cfg.get("seed", 1), notes=notes)
open(pkg + "/README_TRAINING.md", "w", encoding="utf-8").write(text % vals)
print("README_TRAINING.md записан")
