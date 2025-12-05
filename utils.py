# utils.py
import os
import pickle
from datetime import datetime

def ensure_dir(path: str):
    if not path:
        return
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

def labels_save(path: str, labels: dict):
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "wb") as f:
        pickle.dump(labels, f)

def labels_load(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)

def attendance_filename_for_today(folder="attendance_logs"):
    ensure_dir(folder)
    date_str = datetime.now().strftime("%Y-%m-%d")
    return os.path.join(folder, f"attendance_{date_str}.csv")
