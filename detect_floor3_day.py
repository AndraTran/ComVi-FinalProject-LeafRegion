"""
detect_floor3_day.py — Floor 3, 6h sang - 6h toi (den tim / grow light).
"""

import os
import cv2
import numpy as np

SAT_BOOST  = 1.5
VAL_BOOST  = 1.08
BLUR_KERNEL = 5

DARK_LEAF_LOWER  = np.array([150, 70,  40], dtype=np.uint8)
DARK_LEAF_UPPER  = np.array([165, 255, 220], dtype=np.uint8)
BRIGHT_LEAF_LOWER = np.array([140, 25, 210], dtype=np.uint8)
BRIGHT_LEAF_UPPER = np.array([165, 120, 255], dtype=np.uint8)

MIN_LEAF_AREA_RATIO = 0.0008
MAX_CONTOURS = 60


def _make_overlay(image_bgr, mask, alpha=0.35):
    green = np.zeros_like(image_bgr)
    green[:, :, 1] = 255
    mask_3c = cv2.merge([mask, mask, mask])
    colored_region = np.where(mask_3c > 0, green, image_bgr)
    return cv2.addWeighted(colored_region, alpha, image_bgr, 1 - alpha, 0)


def run(image_path: str, output_dir: str) -> dict:
    os.makedirs(output_dir, exist_ok=True)

    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        return {"error": f"Khong doc duoc: {image_path}"}

    h0, w0 = img_bgr.shape[:2]
    if w0 > 960:
        scale = 960 / w0
        img_bgr = cv2.resize(img_bgr, (960, int(h0 * scale)))
    H, W = img_bgr.shape[:2]
    image_area = H * W

    # HSV Enhancement
    hsv_float = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv_float[:, :, 1] = np.clip(hsv_float[:, :, 1] * SAT_BOOST, 0, 255)
    hsv_float[:, :, 2] = np.clip(hsv_float[:, :, 2] * VAL_BOOST, 0, 255)
    enhanced_bgr = cv2.cvtColor(hsv_float.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # HSV Threshold
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    s_channel = hsv[:, :, 1]
    v_channel = hsv[:, :, 2]

    dark_leaf_mask   = cv2.inRange(hsv, DARK_LEAF_LOWER,   DARK_LEAF_UPPER)
    bright_leaf_mask = cv2.inRange(hsv, BRIGHT_LEAF_LOWER, BRIGHT_LEAF_UPPER)

    white_tray_mask = ((s_channel < 22) & (v_channel > 215)).astype(np.uint8) * 255
    not_white_tray  = cv2.bitwise_not(white_tray_mask)

    raw_leaf_mask = cv2.bitwise_or(dark_leaf_mask, bright_leaf_mask)
    raw_leaf_mask = cv2.bitwise_and(raw_leaf_mask, not_white_tray)

    # Morphology
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    kernel_open  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_closed  = cv2.morphologyEx(raw_leaf_mask, cv2.MORPH_CLOSE, kernel_close)
    mask_clean   = cv2.morphologyEx(mask_closed,   cv2.MORPH_OPEN,  kernel_open)

    # Contours
    contours, _ = cv2.findContours(mask_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_leaf_area = MIN_LEAF_AREA_RATIO * image_area

    valid_leaf_contours = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_leaf_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        aspect_ratio = w / (h + 1e-6)
        if aspect_ratio > 12 or aspect_ratio < 0.08:
            continue
        valid_leaf_contours.append(c)

    valid_leaf_contours = sorted(
        valid_leaf_contours, key=cv2.contourArea, reverse=True
    )[:MAX_CONTOURS]

    # Refined Mask
    leaf_mask = np.zeros((H, W), dtype=np.uint8)
    cv2.drawContours(leaf_mask, valid_leaf_contours, -1, 255, thickness=cv2.FILLED)
    kernel_erode  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    refined_mask  = cv2.erode(leaf_mask, kernel_erode, iterations=1)
    kernel_smooth = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    refined_mask  = cv2.morphologyEx(refined_mask, cv2.MORPH_CLOSE, kernel_smooth)

    S_leaf_px         = int(np.sum(refined_mask > 0))
    leaf_area_percent  = 100.0 * S_leaf_px / image_area

    # Output image
    overlay = _make_overlay(img_bgr, refined_mask, alpha=0.38)
    cv2.drawContours(overlay, valid_leaf_contours, -1, (0, 255, 0), 2)
    text_panel = overlay.copy()
    cv2.rectangle(text_panel, (10, 10), (360, 95), (20, 20, 20), -1)
    overlay = cv2.addWeighted(text_panel, 0.55, overlay, 0.45, 0)
    fn = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(overlay, f"Leaf area S: {S_leaf_px} px",         (22, 40), fn, 0.7, (80, 255, 80), 2, cv2.LINE_AA)
    cv2.putText(overlay, f"Leaf ratio: {leaf_area_percent:.2f}%", (22, 72), fn, 0.7, (80, 255, 80), 2, cv2.LINE_AA)

    base     = os.path.splitext(os.path.basename(image_path))[0]
    out_path = os.path.join(output_dir, f"{base}_result.jpg")
    cv2.imwrite(out_path, overlay)

    return {
        "leaf_area_px":  S_leaf_px,
        "leaf_area_pct": round(leaf_area_percent, 2),
        "result_path":   out_path,
        "error":         None,
    }
