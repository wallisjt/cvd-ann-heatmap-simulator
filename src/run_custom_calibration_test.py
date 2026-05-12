"""
run_custom_calibration_test.py

Test script for custom calibrated CVD simulation.

This script:
1. Loads images from data/input
2. Runs standard protan simulation
3. Runs custom calibrated simulation
4. Saves side-by-side comparisons

This is used before adding custom calibration to the GUI.
"""

import cv2
import numpy as np
from pathlib import Path

from cvd_engine import simulate_cvd, simulate_custom_cvd


# ============================================================
# Your current EnChroma-style test result
# ============================================================

CUSTOM_CALIBRATION = {
    "red_response": 12.0,
    "green_response": 87.0,
    "blue_response": 100.0,
}


# ============================================================
# Display helpers
# ============================================================

def add_label(image, label):
    labeled = image.copy()

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.8
    thickness = 2
    padding = 10

    text_size, _ = cv2.getTextSize(label, font, font_scale, thickness)
    text_w, text_h = text_size

    bar_w = text_w + 2 * padding
    bar_h = text_h + 2 * padding

    cv2.rectangle(labeled, (0, 0), (bar_w, bar_h), (0, 0, 0), -1)

    cv2.putText(
        labeled,
        label,
        (padding, padding + text_h),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA
    )

    return labeled


def resize_for_panel(image, target_height=360):
    h, w = image.shape[:2]
    scale = target_height / h

    new_w = int(w * scale)
    new_h = target_height

    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def resize_for_screen(image, max_width=1800, max_height=950):
    h, w = image.shape[:2]

    scale_w = max_width / w
    scale_h = max_height / h
    scale = min(scale_w, scale_h, 1.0)

    new_w = int(w * scale)
    new_h = int(h * scale)

    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def make_comparison(original, protan, custom):
    original = resize_for_panel(original)
    protan = resize_for_panel(protan)
    custom = resize_for_panel(custom)

    original = add_label(original, "Original")
    protan = add_label(protan, "Standard Protan")
    custom = add_label(
        custom,
        f"Custom R{CUSTOM_CALIBRATION['red_response']:.0f} "
        f"G{CUSTOM_CALIBRATION['green_response']:.0f} "
        f"B{CUSTOM_CALIBRATION['blue_response']:.0f}"
    )

    return np.hstack((original, protan, custom))


def get_image_files(input_folder):
    extensions = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff"]

    image_files = []
    for ext in extensions:
        image_files.extend(input_folder.glob(ext))

    return sorted(image_files)


def safe_output_name(image_path):
    return f"custom_calibration_{image_path.stem}.png"


# ============================================================
# Main
# ============================================================

def main():
    project_root = Path(__file__).resolve().parents[1]
    input_folder = project_root / "data" / "input"
    output_folder = project_root / "data" / "output" / "custom_calibration_tests"

    output_folder.mkdir(parents=True, exist_ok=True)

    image_files = get_image_files(input_folder)

    if not image_files:
        print(f"No images found in: {input_folder}")
        return

    print(f"Found {len(image_files)} image(s).")
    print(f"Custom calibration: {CUSTOM_CALIBRATION}")
    print("-" * 60)

    for image_path in image_files:
        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Could not read: {image_path.name}")
            continue

        print(f"Processing: {image_path.name}")

        protan = simulate_cvd(
            image,
            mode="protan",
            severity=1.0,
            keep_luminance=True
        )

        custom = simulate_custom_cvd(
            image,
            red_response=CUSTOM_CALIBRATION["red_response"],
            green_response=CUSTOM_CALIBRATION["green_response"],
            blue_response=CUSTOM_CALIBRATION["blue_response"],
            keep_luminance=True
        )

        comparison = make_comparison(image, protan, custom)

        output_path = output_folder / safe_output_name(image_path)
        cv2.imwrite(str(output_path), comparison)

        print(f"Saved: {output_path.name}")

        display = resize_for_screen(comparison)
        cv2.imshow(f"Custom Calibration Test | {image_path.name}", display)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    print("-" * 60)
    print("Custom calibration testing complete.")


if __name__ == "__main__":
    main()