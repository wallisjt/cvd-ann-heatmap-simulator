"""
run_metrics.py

Validation metrics for the CVD simulator.

This script:
1. Loads every image in data/input
2. Runs protan, deutan, and tritan simulation
3. Computes image-difference and color-opponent metrics
4. Saves results to data/output/metrics/cvd_metrics.csv

These metrics help show that the simulator is doing more than applying
a simple visual filter.
"""

import csv
import cv2
import numpy as np
from pathlib import Path

from cvd_engine import simulate_cvd


# ============================================================
# Default simulator settings
# ============================================================

DEFAULT_SEVERITY = {
    "protan": 1.0,
    "deutan": 0.90,
    "tritan": 0.45,
}

KEEP_LUMINANCE = True


# ============================================================
# Image helpers
# ============================================================

def get_image_files(input_folder):
    """
    Return sorted list of image files.
    """
    extensions = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff"]

    image_files = []
    for ext in extensions:
        image_files.extend(input_folder.glob(ext))

    return sorted(image_files)


def bgr_to_rgb_float(image_bgr):
    """
    Convert BGR uint8 OpenCV image to RGB float image in [0, 1].
    """
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_rgb = image_rgb.astype(np.float32) / 255.0
    return image_rgb


def compute_luminance(rgb_float):
    """
    Compute Rec.709 luminance from RGB image in [0, 1].
    """
    r = rgb_float[..., 0]
    g = rgb_float[..., 1]
    b = rgb_float[..., 2]

    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def compute_rg_opponent(rgb_float):
    """
    Red-green opponent channel.

    Positive values lean red.
    Negative values lean green.
    """
    r = rgb_float[..., 0]
    g = rgb_float[..., 1]

    return r - g


def compute_by_opponent(rgb_float):
    """
    Blue-yellow opponent channel.

    Positive values lean blue.
    Negative values lean yellow.
    """
    r = rgb_float[..., 0]
    g = rgb_float[..., 1]
    b = rgb_float[..., 2]

    yellow = 0.5 * (r + g)

    return b - yellow


def safe_percent_reduction(original_value, simulated_value):
    """
    Percent reduction from original to simulated.

    Example:
        original std = 0.50
        simulated std = 0.25
        reduction = 50%
    """
    if abs(original_value) < 1e-8:
        return 0.0

    return 100.0 * (1.0 - simulated_value / original_value)


# ============================================================
# Metric functions
# ============================================================

def mean_rgb_absolute_difference(original_bgr, simulated_bgr):
    """
    Mean absolute RGB difference in 0-255 units.
    """
    original = original_bgr.astype(np.float32)
    simulated = simulated_bgr.astype(np.float32)

    diff = np.abs(original - simulated)

    return float(np.mean(diff))


def mean_lab_delta_e(original_bgr, simulated_bgr):
    """
    Approximate perceptual color difference using CIE76 Delta E in Lab space.

    This is not perfect, but it is useful as a simple perceptual difference
    metric for a class project.
    """
    original_lab = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    simulated_lab = cv2.cvtColor(simulated_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    delta = original_lab - simulated_lab
    delta_e = np.sqrt(np.sum(delta ** 2, axis=2))

    return float(np.mean(delta_e))


def compute_metrics(original_bgr, simulated_bgr):
    """
    Compute all validation metrics for one original/simulated pair.
    """
    original_rgb = bgr_to_rgb_float(original_bgr)
    simulated_rgb = bgr_to_rgb_float(simulated_bgr)

    # Basic difference metrics
    mean_rgb_diff = mean_rgb_absolute_difference(original_bgr, simulated_bgr)
    mean_delta_e = mean_lab_delta_e(original_bgr, simulated_bgr)

    # Luminance preservation metric
    y_original = compute_luminance(original_rgb)
    y_simulated = compute_luminance(simulated_rgb)

    mean_luminance_abs_diff = float(np.mean(np.abs(y_original - y_simulated)))

    # Opponent contrast metrics
    rg_original = compute_rg_opponent(original_rgb)
    rg_simulated = compute_rg_opponent(simulated_rgb)

    by_original = compute_by_opponent(original_rgb)
    by_simulated = compute_by_opponent(simulated_rgb)

    rg_original_std = float(np.std(rg_original))
    rg_simulated_std = float(np.std(rg_simulated))

    by_original_std = float(np.std(by_original))
    by_simulated_std = float(np.std(by_simulated))

    rg_contrast_reduction_percent = safe_percent_reduction(
        rg_original_std,
        rg_simulated_std
    )

    by_contrast_reduction_percent = safe_percent_reduction(
        by_original_std,
        by_simulated_std
    )

    return {
        "mean_rgb_abs_diff": mean_rgb_diff,
        "mean_lab_delta_e": mean_delta_e,
        "mean_luminance_abs_diff": mean_luminance_abs_diff,
        "rg_original_std": rg_original_std,
        "rg_simulated_std": rg_simulated_std,
        "rg_contrast_reduction_percent": rg_contrast_reduction_percent,
        "by_original_std": by_original_std,
        "by_simulated_std": by_simulated_std,
        "by_contrast_reduction_percent": by_contrast_reduction_percent,
    }


# ============================================================
# Main processing
# ============================================================

def process_image(image_path, output_folder):
    """
    Process one image and return metric rows.
    """
    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Could not read image: {image_path.name}")
        return []

    print(f"Processing metrics for: {image_path.name}")

    rows = []

    for mode, severity in DEFAULT_SEVERITY.items():
        simulated = simulate_cvd(
            image,
            mode=mode,
            severity=severity,
            keep_luminance=KEEP_LUMINANCE
        )

        metrics = compute_metrics(image, simulated)

        row = {
            "image": image_path.name,
            "mode": mode,
            "severity": severity,
            **metrics
        }

        rows.append(row)

    return rows


def write_csv(rows, csv_path):
    """
    Write metric rows to CSV.
    """
    if not rows:
        print("No rows to write.")
        return

    fieldnames = list(rows[0].keys())

    with open(csv_path, mode="w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            writer.writerow(row)


def print_summary(rows):
    """
    Print compact summary to terminal.
    """
    print()
    print("Summary:")
    print("-" * 100)

    header = (
        f"{'Image':30s} "
        f"{'Mode':8s} "
        f"{'Sev':>5s} "
        f"{'RGB diff':>10s} "
        f"{'DeltaE':>10s} "
        f"{'Lum diff':>10s} "
        f"{'RG red%':>10s} "
        f"{'BY red%':>10s}"
    )

    print(header)
    print("-" * 100)

    for row in rows:
        print(
            f"{row['image'][:30]:30s} "
            f"{row['mode']:8s} "
            f"{row['severity']:5.2f} "
            f"{row['mean_rgb_abs_diff']:10.3f} "
            f"{row['mean_lab_delta_e']:10.3f} "
            f"{row['mean_luminance_abs_diff']:10.5f} "
            f"{row['rg_contrast_reduction_percent']:10.2f} "
            f"{row['by_contrast_reduction_percent']:10.2f}"
        )

    print("-" * 100)


def main():
    project_root = Path(__file__).resolve().parents[1]
    input_folder = project_root / "data" / "input"
    output_folder = project_root / "data" / "output" / "metrics"

    output_folder.mkdir(parents=True, exist_ok=True)

    image_files = get_image_files(input_folder)

    if not image_files:
        print(f"No images found in: {input_folder}")
        return

    all_rows = []

    print(f"Found {len(image_files)} image(s).")
    print(f"Default severity settings: {DEFAULT_SEVERITY}")
    print(f"Keep luminance: {KEEP_LUMINANCE}")
    print("-" * 60)

    for image_path in image_files:
        rows = process_image(image_path, output_folder)
        all_rows.extend(rows)

    csv_path = output_folder / "cvd_metrics.csv"
    write_csv(all_rows, csv_path)

    print("-" * 60)
    print(f"Saved metrics CSV: {csv_path}")

    print_summary(all_rows)


if __name__ == "__main__":
    main()