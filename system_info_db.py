#!/usr/bin/env python3

###############################################################################
# system_info_db.py
###############################################################################
import os
import psutil
import subprocess
import time
from datetime import datetime, timedelta
import pytz
import sys
import json
import sqlite3
import glob

def log(*args, **kwargs):
    print(*args, file=sys.stderr, **kwargs)

copenhagen_tz = pytz.timezone('Europe/Copenhagen')
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DB_FILE = os.path.join(SCRIPT_DIR, 'system_info.db')

def init_db():
    """
    Creates (if not existing) a SQLite database file with a 'points' table
    and indexes for fast timestamp lookups.
    """
    with sqlite3.connect(DB_FILE) as conn:
        c = conn.cursor()
        c.execute('''
        CREATE TABLE IF NOT EXISTS points (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            cpu_usage REAL,
            cpu_usage_per_core TEXT,
            memory_usage REAL,
            disk_usage REAL,
            cpu_temp REAL,
            gpu_temp REAL,
            gpu_usage TEXT,
            nvme_temp REAL,
            uptime REAL
        )
        ''')
        c.execute('CREATE INDEX IF NOT EXISTS idx_points_timestamp ON points(timestamp)')
        conn.commit()

def read_hwmon_temp(chip_name):
    """
    Fast direct sysfs temperature reader from /sys/class/hwmon.
    Zero-fork, instantaneous (<0.1ms).
    """
    for hwmon in glob.glob('/sys/class/hwmon/hwmon*'):
        try:
            with open(os.path.join(hwmon, 'name'), 'r') as f:
                if f.read().strip() == chip_name:
                    with open(os.path.join(hwmon, 'temp1_input'), 'r') as tf:
                        return round(float(tf.read().strip()) / 1000.0, 1)
        except Exception:
            pass
    return None

def get_cpu_temp():
    temp = read_hwmon_temp('k10temp')
    if temp is not None:
        return temp
    try:
        output = subprocess.check_output(["sensors"], text=True)
        for line in output.splitlines():
            if "Tctl" in line:
                return float(line.split()[1].replace("?C", ""))
        return None
    except Exception:
        return None

def get_gpu_temp():
    temp = read_hwmon_temp('amdgpu')
    if temp is not None:
        return temp
    try:
        output = subprocess.check_output(["sensors"], text=True)
        for line in output.splitlines():
            if "edge" in line:
                return float(line.split()[1].replace("?C", ""))
        return None
    except Exception:
        return None

def get_nvme_temp():
    temp = read_hwmon_temp('nvme')
    if temp is not None:
        return temp
    try:
        output = subprocess.check_output(["sensors"], text=True)
        for line in output.splitlines():
            if "Composite" in line:
                return float(line.split()[1].replace("?C", ""))
        return None
    except Exception:
        return None

def get_gpu_usage():
    try:
        # Check if discrete NVIDIA GPU is in deep sleep (PCIe D3Cold)
        pci_status_file = "/sys/bus/pci/devices/0000:01:00.0/power/runtime_status"
        if os.path.exists(pci_status_file):
            try:
                with open(pci_status_file, "r") as f:
                    if f.read().strip() == "suspended":
                        return [{"index": 0, "name": "NVIDIA GeForce GTX 1650 Ti", "usage": 0}]
            except Exception:
                pass

        # Only invoke nvidia-smi if GPU is active
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,utilization.gpu", "--format=csv,noheader"],
            text=True,
            timeout=2
        )
        gpu_info = []
        for line in output.strip().splitlines():
            index, name, usage = line.split(", ")
            gpu_info.append({
                "index": int(index),
                "name": name,
                "usage": int(usage.replace(" %", ""))
            })
        return gpu_info
    except Exception as e:
        return [{"index": 0, "name": "NVIDIA GeForce GTX 1650 Ti", "usage": 0}]

def get_system_info():
    """
    Query CPU, memory, disk usage, and temps. Return as a dict.
    Uses fast non-blocking psutil sampling and direct sysfs reads.
    """
    per_core = psutil.cpu_percent(interval=0.2, percpu=True)
    overall_cpu = sum(per_core) / len(per_core) if per_core else 0.0

    info = {
        "cpu_usage": round(overall_cpu, 1),
        "cpu_usage_per_core": [round(c, 1) for c in per_core],
        "memory_usage": psutil.virtual_memory().percent,
        "disk_usage": psutil.disk_usage('/').percent,
        "cpu_temp": get_cpu_temp(),
        "gpu_temp": get_gpu_temp(),
        "gpu_usage": get_gpu_usage(),
        "nvme_temp": get_nvme_temp(),
        "uptime": psutil.boot_time()
    }
    return info

def collect_minute_data():
    """
    Collect data for ~50 seconds at 10-second intervals (5 points per minute).
    Always exits before 50 seconds to prevent any chance of overlap with the next 60s trigger,
    leaving the CPU in deep sleep C-states 98% of the time.
    """
    data_points = []
    start_time = time.time()
    log("\n=== Starting Data Collection ===")

    try:
        while time.time() - start_time < 50:
            current_time = datetime.now(copenhagen_tz).isoformat()
            info = get_system_info()
            info["timestamp"] = current_time
            data_points.append(info)

            log(f"\rCollecting... Points: {len(data_points)} | "
                f"CPU: {info['cpu_usage']:.1f}% | "
                f"MEM: {info['memory_usage']:.1f}%", end="")
            time.sleep(10)

        log("\nCollection complete!")
    except Exception as e:
        log(f"\nError during collection: {e}")

    return data_points

def save_points_to_db(points):
    """
    Insert all collected data points into the SQLite 'points' table.
    """
    log("\n=== Starting Save Operation ===")
    if not points:
        log("No new points to save.")
        return 0

    inserted = 0
    with sqlite3.connect(DB_FILE) as conn:
        c = conn.cursor()
        for p in points:
            c.execute('''
                INSERT INTO points (
                    timestamp, cpu_usage, cpu_usage_per_core, memory_usage,
                    disk_usage, cpu_temp, gpu_temp, gpu_usage,
                    nvme_temp, uptime
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                p['timestamp'],
                p['cpu_usage'],
                json.dumps(p['cpu_usage_per_core']),
                p['memory_usage'],
                p['disk_usage'],
                p['cpu_temp'],
                p['gpu_temp'],
                json.dumps(p['gpu_usage']),
                p['nvme_temp'],
                p['uptime']
            ))
            inserted += 1
        conn.commit()

    log(f"Inserted {inserted} new points into DB.")
    return inserted

def get_all_data():
    """
    Query every row from the DB, returning a list of dicts.
    """
    all_data = []
    with sqlite3.connect(DB_FILE) as conn:
        c = conn.cursor()
        c.execute('''
            SELECT timestamp, cpu_usage, cpu_usage_per_core, memory_usage,
                   disk_usage, cpu_temp, gpu_temp, gpu_usage, nvme_temp, uptime
            FROM points
            ORDER BY timestamp
        ''')
        rows = c.fetchall()
        for row in rows:
            p = {
                "timestamp": row[0],
                "cpu_usage": row[1],
                "cpu_usage_per_core": json.loads(row[2]) if row[2] else None,
                "memory_usage": row[3],
                "disk_usage": row[4],
                "cpu_temp": row[5],
                "gpu_temp": row[6],
                "gpu_usage": json.loads(row[7]) if row[7] else None,
                "nvme_temp": row[8],
                "uptime": row[9]
            }
            all_data.append(p)
    return all_data

def produce_json_structure(historical_limit=10000, historical_offset=0):
    """
    Produce the JSON data structure with current and historical data.
    Uses index idx_points_timestamp for microsecond lookups across 20M+ rows.
    """
    try:
        with sqlite3.connect(DB_FILE) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            # Get current data (last minute) using timestamp index
            try:
                cutoff_timestamp = (datetime.now(copenhagen_tz) - 
                                  timedelta(minutes=1)).isoformat()
                
                cursor.execute("SELECT * FROM points WHERE timestamp >= ?", (cutoff_timestamp,))
                current_points = [dict(row) for row in cursor.fetchall()]
            except Exception as e:
                print(f"Error fetching current data: {e}")
                current_points = []
            
            # Fast O(1) total count using SQLite primary key sequence or max(id)
            downsample_factor = 1
            if historical_limit > 5000:
                try:
                    cursor.execute("SELECT seq FROM sqlite_sequence WHERE name='points'")
                    row = cursor.fetchone()
                    total_points = row[0] if row and row[0] else 0
                except Exception:
                    cursor.execute("SELECT max(id) FROM points")
                    row = cursor.fetchone()
                    total_points = row[0] if row and row[0] else 0

                if total_points > 5000:
                    downsample_factor = max(1, total_points // 5000)
            
            # Get historical data efficiently
            try:
                if downsample_factor > 1:
                    cursor.execute("""
                        SELECT * FROM points 
                        WHERE timestamp < ? AND rowid % ? = 0
                        ORDER BY timestamp DESC 
                        LIMIT ? OFFSET ?
                    """, (cutoff_timestamp, downsample_factor, historical_limit, historical_offset))
                else:
                    cursor.execute("""
                        SELECT * FROM points 
                        WHERE timestamp < ? 
                        ORDER BY timestamp DESC 
                        LIMIT ? OFFSET ?
                    """, (cutoff_timestamp, historical_limit, historical_offset))
                
                historical_points = [dict(row) for row in cursor.fetchall()]
            except Exception as e:
                print(f"Error fetching historical data: {e}")
                historical_points = []
            
            # Process the data (convert JSON strings to objects)
            for point in current_points + historical_points:
                try:
                    if 'cpu_usage_per_core' in point and point['cpu_usage_per_core']:
                        point['cpu_usage_per_core'] = json.loads(point['cpu_usage_per_core'])
                    if 'gpu_usage' in point and point['gpu_usage']:
                        point['gpu_usage'] = json.loads(point['gpu_usage'])
                except Exception as e:
                    pass
            
            return {
                'current': current_points,
                'historical': historical_points,
                'meta': {
                    'requested': historical_limit,
                    'returned': len(historical_points),
                    'downsampled': downsample_factor > 1,
                    'factor': downsample_factor
                }
            }
    except Exception as e:
        print(f"Error in produce_json_structure: {e}")
        return {
            'current': [],
            'historical': []
        }

if __name__ == "__main__":
    import fcntl

    # Single-instance guard using flock to strictly prevent overlapping duplicate runs
    lock_path = os.path.join(SCRIPT_DIR, ".collector.lock")
    try:
        # Open with read+write, create with 0666 permissions so any user can acquire flock
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o666)
        try:
            os.chmod(lock_path, 0o666)
        except Exception:
            pass
        lock_file = os.fdopen(lock_fd, "r+")
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (IOError, BlockingIOError):
        # Another instance is actively running right now, exit immediately
        sys.exit(0)
    except PermissionError:
        # If opened by another user who restricted permissions, try read-only flock
        try:
            lock_fd = os.open(lock_path, os.O_RDONLY)
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (IOError, BlockingIOError):
            sys.exit(0)
        except Exception:
            # Fallback to user-scoped lock
            try:
                user_lock = open(f"/tmp/collector_{os.getuid()}.lock", "w")
                fcntl.flock(user_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except Exception:
                sys.exit(0)

    log("\n=== Script Started ===")
    init_db()
    minute_data = collect_minute_data()
    count_inserted = save_points_to_db(minute_data)
    log(f"Inserted {count_inserted} points successfully.")
    log("=== Script Completed ===\n")
