#!/usr/bin/env python3
"""Collect about a minute of system stats and save them. Run by a systemd timer."""
import fcntl
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import psutil

import stats_db

COLLECT_SECONDS = 50  # finishes before the timer's next run
SAMPLE_INTERVAL = 10
LOCK_FILE = Path(stats_db.DB_FILE).with_name(".collector.lock")

# Lets us skip nvidia-smi, which would wake the GPU up, while it is suspended.
GPU_POWER_STATUS = Path("/sys/bus/pci/devices/0000:01:00.0/power/runtime_status")
GPU_NAME = "NVIDIA GeForce GTX 1650 Ti"


def read_temp(chip, sensors_label):
    """Read a temperature from sysfs, or from `sensors` if the chip isn't there."""
    for hwmon in Path("/sys/class/hwmon").glob("hwmon*"):
        try:
            if (hwmon / "name").read_text().strip() == chip:
                return round(int((hwmon / "temp1_input").read_text()) / 1000, 1)
        except (OSError, ValueError):
            continue
    try:
        output = subprocess.check_output(["sensors"], text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    match = re.search(rf"{sensors_label}:\s*\+?(-?[\d.]+)", output)
    return float(match.group(1)) if match else None


def get_gpu_usage():
    try:
        if GPU_POWER_STATUS.read_text().strip() == "suspended":
            return [{"index": 0, "name": GPU_NAME, "usage": 0}]
    except OSError:
        pass
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,utilization.gpu",
             "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        )
        gpus = []
        for line in output.strip().splitlines():
            index, name, usage = line.split(", ")
            gpus.append({"index": int(index), "name": name, "usage": int(usage)})
        return gpus
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        print(f"Could not read GPU usage: {e}", file=sys.stderr)
        return None


def get_system_info():
    per_core = psutil.cpu_percent(interval=0.2, percpu=True)
    return {
        "timestamp": datetime.now(stats_db.TIMEZONE).isoformat(),
        "cpu_usage": round(sum(per_core) / len(per_core), 1),
        "cpu_usage_per_core": per_core,
        "memory_usage": psutil.virtual_memory().percent,
        "disk_usage": psutil.disk_usage("/").percent,
        "cpu_temp": read_temp("k10temp", "Tctl"),
        "gpu_temp": read_temp("amdgpu", "edge"),
        "gpu_usage": get_gpu_usage(),
        "nvme_temp": read_temp("nvme", "Composite"),
        "uptime": psutil.boot_time(),
    }


def main():
    with open(LOCK_FILE, "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Another collector is already running", file=sys.stderr)
            return

        stats_db.init_db()
        points = []
        start = time.monotonic()
        while time.monotonic() - start < COLLECT_SECONDS:
            points.append(get_system_info())
            time.sleep(SAMPLE_INTERVAL)
        stats_db.save_points(points)
        print(f"Saved {len(points)} points", file=sys.stderr)


if __name__ == "__main__":
    main()
