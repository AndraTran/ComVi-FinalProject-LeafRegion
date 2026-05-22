"""
monitor_simple.py — Chup anh + detect leaf region moi 1 tieng.
Tu dong switch giua day/night detector theo gio thuc te.

Lich:
    06:00 - 18:00  -> detector BAN NGAY (den tim / grow light)
    18:00 - 22:00  -> detector BAN DEM  (anh sang binh thuong)
    22:00 - 06:00  -> van chup anh, dung detector ban dem

Chay: python monitor_simple.py
Dung: Ctrl+C
"""

import sys
import os
import time
import logging
import cv2
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

import detect_floor2_day
import detect_floor2_night
import detect_floor3_day
import detect_floor3_night

# ── Cau hinh ──────────────────────────────────────────────────────────────────
# Gio bat dau / ket thuc ban ngay (den tim)
DAY_START = 6   # 6h sang
DAY_END   = 18  # 6h toi

# Gio bat dau / ket thuc ban dem (anh sang binh thuong)
NIGHT_START = 18  # 6h toi
NIGHT_END   = 22  # 10h toi

CAMERAS = [
    {
        "index":        1,
        "label":        "cam2_floor2",
        "detector_day":   detect_floor2_day,
        "detector_night": detect_floor2_night,
    },
    {
        "index":        0,
        "label":        "cam3_floor3",
        "detector_day":   detect_floor3_day,
        "detector_night": detect_floor3_night,
    },
]

INTERVAL_SEC  = 3600
WARMUP_FRAMES = 30
WARMUP_SLEEP  = 2
SNAPSHOT_ROOT = r"C:\Users\admin\Downloads\plant_monitor\snapshots"
LOG_FILE      = r"C:\Users\admin\Downloads\plant_monitor\monitor.log"
BACKEND       = cv2.CAP_DSHOW
# ──────────────────────────────────────────────────────────────────────────────

os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)


def get_detector(cam: dict):
    """Chon detector phu hop theo gio hien tai."""
    hour = datetime.now().hour
    if DAY_START <= hour < DAY_END:
        return cam["detector_day"], "DAY"
    else:
        return cam["detector_night"], "NIGHT"


def get_day_dir() -> str:
    day  = datetime.now().strftime("%Y-%m-%d")
    path = os.path.join(SNAPSHOT_ROOT, day)
    os.makedirs(path, exist_ok=True)
    return path


def capture_one(cam_index: int, label: str, out_dir: str):
    try:
        cap = cv2.VideoCapture(cam_index, BACKEND)
        if not cap.isOpened():
            log.warning(f"{label}: khong mo duoc camera index={cam_index}")
            return None

        time.sleep(WARMUP_SLEEP)

        for _ in range(WARMUP_FRAMES):
            cap.read()

        ret, frame = cap.read()
        cap.release()

        if not ret or frame is None:
            log.warning(f"{label}: khong doc duoc frame")
            return None

        ts   = datetime.now().strftime("%H%M%S")
        path = os.path.join(out_dir, f"{label}_{ts}.jpg")
        cv2.imwrite(path, frame)
        log.info(f"CHUP   {label} -> {os.path.basename(path)}  ({frame.shape[1]}x{frame.shape[0]})")
        return path

    except Exception as e:
        log.error(f"{label}: loi chup anh – {e}")
        return None


def detect_one(detector, mode: str, image_path: str, out_dir: str, label: str):
    try:
        result = detector.run(image_path, out_dir)
        if result.get("error"):
            log.error(f"{label}: detect loi – {result['error']}")
        else:
            log.info(
                f"DETECT {label} [{mode}] -> "
                f"leaf={result['leaf_area_px']} px  "
                f"ratio={result['leaf_area_pct']}%  "
                f"saved={os.path.basename(result['result_path'])}"
            )
    except Exception as e:
        log.error(f"{label}: detect exception – {e}")


def run_cycle():
    hour = datetime.now().hour
    log.info(f"══ Bat dau chu ky (gio={hour}h) ══")
    day_dir = get_day_dir()

    for cam in CAMERAS:
        img_path = capture_one(cam["index"], cam["label"], day_dir)
        time.sleep(1.5)
        if img_path:
            detector, mode = get_detector(cam)
            detect_one(detector, mode, img_path, day_dir, cam["label"])

    log.info("══ Xong chu ky ══")


def main():
    log.info("=== Plant Monitor bat dau ===")
    log.info(f"Day   : {DAY_START}h - {DAY_END}h  (den tim)")
    log.info(f"Night : {NIGHT_START}h - {NIGHT_END}h  (anh sang binh thuong)")
    log.info(f"Interval: {INTERVAL_SEC // 60} phut | Luu tai: {SNAPSHOT_ROOT}")

    run_cycle()

    while True:
        log.info(f"Cho {INTERVAL_SEC // 60} phut den chu ky tiep theo...")
        time.sleep(INTERVAL_SEC)
        run_cycle()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log.info("Da dung (Ctrl+C).")
