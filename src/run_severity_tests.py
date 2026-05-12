"""
run_severity_tests.py

Severity testing script for the CVD simulator.

This script:
1. Loads images from data/input
2. Runs one CVD mode at multiple severities
3. Saves a horizontal comparison strip
4. Shows the strip on screen

This helps tune default severity values for:
- protan
- deutan
- tritan
"""

import cv2
import numpy as np
from pathlib import Path

from cvd_engine import simulate_cvd


# ============================================================
# Test settings
# ============================================================

SEVERITY_TESTS = {
    "protan": [0.60, 0.75, 0.85, 1.00],
    "deutan": [0.60, 0.75, 0.90, 1.00],
    "tritan": [0.35, 0.45, 0.55, 0.65, 0.75],
}

MODES_TO_TEST = ["protan", "deutan", "tritan"]

KEEP_LUMINANCE = True


# ============================================================
# Display helpers
# ============================================================

def resize_for_panel(image, target_height=360):
    """
    Resize image to a fixed height while preserving aspect ratio.
    This keeps all images in a severity strip the same height.
    """
    h, w = image.shape[:2]

    scale = target_height / h
    new_w = int(w * scale)
    new_h = target_height

    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def resize_for_screen(image, max_width=1800, max_height=950):
    """
    Resize large output so it fits on screen.
    """
    h, w = image.shape[:2]

    scale_w = max_width / w
    scale_h = max_height / h
    scale = min(scale_w, scale_h, 1.0)

    new_w = int(w * scale)
    new_h = int(h * scale)

    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def add_label(image, label):
    """
    Add a black label bar to the top-left corner.
    """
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


def make_severity_strip(image, mode, severities, keep_luminance=True):
    """
    Make a horizontal strip:

        Original | mode 0.35 | mode 0.45 | mode 0.55 | ...
    """

    panels = []

    original_panel = resize_for_panel(image)
    original_panel = add_label(original_panel, "Original")
    panels.append(original_panel)

    for severity in severities:
        simulated = simulate_cvd(
            image,
            mode=mode,
            severity=severity,
            keep_luminance=keep_luminance
        )

        simulated = resize_for_panel(simulated)
        simulated = add_label(simulated, f"{mode.capitalize()} {severity:.2f}")
        panels.append(simulated)

    return np.hstack(panels)


# ============================================================
# File helpers
# ============================================================

def get_image_files(input_folder):
    """
    Return sorted list of image files from the input folder.
    """
    extensions = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff"]

    image_files = []
    for ext in extensions:
        image_files.extend(input_folder.glob(ext))

    return sorted(image_files)


def safe_output_name(mode, image_path):
    """
    Create an output filename for the severity strip.
    """
    return f"severity_{mode}_{image_path.stem}.png"


# ============================================================
# Main processing
# ============================================================

def process_image_for_mode(image_path, output_folder, mode):
    """
    Process one image for one CVD mode across multiple severities.
    """
    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Could not read image: {image_path.name}")
        return

    severities = SEVERITY_TESTS[mode]

    print(f"Testing {mode} severities for: {image_path.name}")
    print(f"Severities: {severities}")

    strip = make_severity_strip(
        image=image,
        mode=mode,
        severities=severities,
        keep_luminance=KEEP_LUMINANCE
    )

    output_path = output_folder / safe_output_name(mode, image_path)
    cv2.imwrite(str(output_path), strip)

    print(f"Saved: {output_path.name}")

    display = resize_for_screen(strip)
    cv2.imshow(f"Severity Test | {mode} | {image_path.name}", display)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main():
    project_root = Path(__file__).resolve().parents[1]
    input_folder = project_root / "data" / "input"
    output_folder = project_root / "data" / "output" / "severity_tests"

    output_folder.mkdir(parents=True, exist_ok=True)

    image_files = get_image_files(input_folder)

    if not image_files:
        print(f"No images found in: {input_folder}")
        return

    print(f"Found {len(image_files)} image(s).")
    print(f"Modes to test: {MODES_TO_TEST}")
    print(f"Keep luminance: {KEEP_LUMINANCE}")
    print("-" * 60)

    for image_path in image_files:
        for mode in MODES_TO_TEST:
            process_image_for_mode(
                image_path=image_path,
                output_folder=output_folder,
                mode=mode
            )

    print("-" * 60)
    print("Severity testing complete.")


if __name__ == "__main__":
    main()