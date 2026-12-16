# C:\Users\CifronPro\Desktop\cv\cv_article3\scripts\run_all_experiments.py
import ctypes
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG_PATH = ROOT / "results" / "overnight_run.log"
PY = sys.executable

# Windows anti-sleep flags: держит систему бодрой (экран может гаснуть), пока идёт расчёт
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def set_prevent_sleep(enable: bool):
    if os.name == "nt":
        flags = (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if enable else ES_CONTINUOUS
        ctypes.windll.kernel32.SetThreadExecutionState(flags)


TASKS = [
    # 1. Быстрая переоценка уже обученных seed 42 (~30 сек — сразу видно, что всё работает)
    ("YOLO26s-seg seed 42 (eval-only)", [PY, "scripts/train_yolo26.py", "--seeds", "42", "--eval-only"]),
    ("RF-DETR-Seg-S seed 42 (eval-only)", [PY, "scripts/train_rfdetr.py", "--seeds", "42", "--eval-only"]),

    # 2. Полная 3-сидовая линейка DINO (обновлённый код v4: base -> op_moe -> op_edl)
    ("DINO-Base (seeds 42, 123, 2026)", [PY, "scripts/train_op_edl_dino.py", "--mode", "base", "--seeds", "42", "123", "2026"]),
    ("DINO+OP-MoE (seeds 42, 123, 2026)", [PY, "scripts/train_op_edl_dino.py", "--mode", "op_moe", "--seeds", "42", "123", "2026"]),
    ("OP-EDL-DINO (seeds 42, 123, 2026)", [PY, "scripts/train_op_edl_dino.py", "--mode", "op_edl", "--seeds", "42", "123", "2026"]),

    # 3. Абляция вклада синтетических данных (без syn_ в train_aug)
    ("OP-EDL-DINO no-syn (seeds 42, 123, 2026)", [PY, "scripts/train_op_edl_dino.py", "--mode", "op_edl", "--exclude-syn", "--seeds", "42", "123", "2026"]),

    # 4. Оставшиеся сиды внешних SOTA-бейзлайнов 2025-2026
    ("YOLO26s-seg (seeds 123, 2026)", [PY, "scripts/train_yolo26.py", "--seeds", "123", "2026"]),
    ("RF-DETR-Seg-S (seeds 123, 2026)", [PY, "scripts/train_rfdetr.py", "--seeds", "123", "2026"]),

    # 5. Финальная сводка всех прогонов и mean +- std
    ("Summary table", [PY, "test_script.py"]),
]


def run_step(name: str, cmd: list[str], log_f) -> tuple[bool, float]:
    t0 = time.perf_counter()
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    banner = f"\n[{ts}] >>> START: {name}\nCMD: {' '.join(cmd)}\n"
    print(banner, flush=True)
    log_f.write(banner)
    log_f.flush()

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        log_f.write(line)
    proc.wait()

    dt = time.perf_counter() - t0
    ok = proc.returncode == 0
    status = "OK" if ok else f"FAILED (code={proc.returncode})"
    footer = f"\n[{datetime.now().strftime('%H:%M:%S')}] <<< {status}: {name} ({dt / 60.0:.1f} min)\n"
    print(footer, flush=True)
    log_f.write(footer)
    log_f.flush()
    return ok, dt


def main():
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    set_prevent_sleep(True)
    t_total = time.perf_counter()
    results = []

    try:
        with LOG_PATH.open("w", encoding="utf-8") as log_f:
            for name, cmd in TASKS:
                ok, dt = run_step(name, cmd, log_f)
                results.append((name, ok, dt))

            summary = ["\n==================== ИТОГИ НОЧНОГО ПРОГОНА ===================="]
            for name, ok, dt in results:
                mark = "[OK]  " if ok else "[FAIL]"
                summary.append(f"{mark} {name:44s} | {dt / 60.0:5.1f} min")
            summary.append(f"Общее время: {(time.perf_counter() - t_total) / 60.0:.1f} min")
            summary_txt = "\n".join(summary) + "\n"
            print(summary_txt, flush=True)
            log_f.write(summary_txt)
    finally:
        set_prevent_sleep(False)


if __name__ == "__main__":
    main()