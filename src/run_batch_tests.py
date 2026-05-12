"""
run_batch_tests.py

Batch testing script for the CVD simulator.

This script:
1. Loads every image from data/input
2. Runs protan, deutan, and tritan simulations
3. Saves individual outputs
4. Saves comparison panels
5. Shows each comparison on screen

This file is for testing and validation.
The GUI later will import cvd_engine.py directly.
"""

import cv2
import numpy as np
from pathlib import Path

from cvd_engine import simulate_cvd


DEFAULT_SEVERITY = {
    "protan": 1.0,
    "deutan": 0.90,
    "tritan": 0.45,
}

# ============================================================
# Display helpers
# ============================================================

def resize_image(image, width=None, height=None):
    """
    Resize image while keeping aspect ratio.
    """
    h, w = image.shape[:2]

    if width is None and height is None:
        return image

    if width is not None:
        scale = width / w
        new_size = (width, int(h * scale))
    else:
        scale = height / h
        new_size = (int(w * scale), height)

    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)


def resize_to_match(image, target_shape):
    """
    Resize an image to match another image's height and width.
    """
    target_h, target_w = target_shape[:2]
    return cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_AREA)


def add_label(image, label):
    """
    Add a black label bar to the top-left of an image.
    """
    labeled = image.copy()

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.9
    thickness = 2
    padding = 12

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


def make_four_panel(original, protan, deutan, tritan):
    """
    Create a 2x2 comparison panel:

        Original | Protan
        Deutan   | Tritan
    """
    protan = resize_to_match(protan, original.shape)
    deutan = resize_to_match(deutan, original.shape)
    tritan = resize_to_match(tritan, original.shape)

    original_labeled = add_label(original, "Original")
    protan_labeled = add_label(protan, "Protan")
    deutan_labeled = add_label(deutan, "Deutan")
    tritan_labeled = add_label(tritan, "Tritan")

    top = np.hstack((original_labeled, protan_labeled))
    bottom = np.hstack((deutan_labeled, tritan_labeled))

    return np.vstack((top, bottom))


def make_side_by_side(original, simulated, label):
    """
    Create a side-by-side comparison:

        Original | Simulated
    """
    simulated = resize_to_match(simulated, original.shape)

    original_labeled = add_label(original, "Original")
    simulated_labeled = add_label(simulated, label)

    return np.hstack((original_labeled, simulated_labeled))


def resize_for_screen(image, max_width=1800, max_height=1000):
    """
    Resize large comparison image so it fits on screen.
    """
    h, w = image.shape[:2]

    scale_w = max_width / w
    scale_h = max_height / h
    scale = min(scale_w, scale_h, 1.0)

    new_w = int(w * scale)
    new_h = int(h * scale)

    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


# ============================================================
# File helpers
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


def safe_output_name(prefix, image_path):
    """
    Create output filename while keeping original extension.
    """
    return f"{prefix}_{image_path.stem}.png"


# ============================================================
# Main batch pipeline
# ============================================================

def process_image(image_path, output_folder, keep_luminance=True):
    """
    Process a single input image.
    """
    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Could not read image: {image_path.name}")
        return

    print(f"Processing: {image_path.name}")

    protan = simulate_cvd(
        image,
        mode="protan",
        severity=DEFAULT_SEVERITY["protan"],
        keep_luminance=keep_luminance
    )
    deutan = simulate_cvd(
        image,
        mode="deutan",
        severity=DEFAULT_SEVERITY["deutan"],
        keep_luminance=keep_luminance
    )
    tritan = simulate_cvd(
        image,
        mode="tritan",
        severity=DEFAULT_SEVERITY["tritan"],
        keep_luminance=keep_luminance
    )


    # Save individual simulated images
    cv2.imwrite(str(output_folder / safe_output_name("protan", image_path)), protan)
    cv2.imwrite(str(output_folder / safe_output_name("deutan", image_path)), deutan)
    cv2.imwrite(str(output_folder / safe_output_name("tritan", image_path)), tritan)

    # Save side-by-side panels
    cv2.imwrite(
        str(output_folder / safe_output_name("side_protan", image_path)),
        make_side_by_side(image, protan, "Protan")
    )

    cv2.imwrite(
        str(output_folder / safe_output_name("side_deutan", image_path)),
        make_side_by_side(image, deutan, "Deutan")
    )

    cv2.imwrite(
        str(output_folder / safe_output_name("side_tritan", image_path)),
        make_side_by_side(image, tritan, "Tritan")
    )

    # Save 4-panel comparison
    comparison = make_four_panel(image, protan, deutan, tritan)

    comparison_path = output_folder / safe_output_name("comparison", image_path)
    cv2.imwrite(str(comparison_path), comparison)

    print(f"Saved: {comparison_path.name}")

    # Show on screen
    display = resize_for_screen(comparison)
    cv2.imshow(f"Comparison | {image_path.name}", display)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main():
    project_root = Path(__file__).resolve().parents[1]
    input_folder = project_root / "data" / "input"
    output_folder = project_root / "data" / "output"

    output_folder.mkdir(exist_ok=True)

    keep_luminance = True

    image_files = get_image_files(input_folder)

    if not image_files:
        print(f"No images found in: {input_folder}")
        return

    print(f"Found {len(image_files)} image(s).")
    print(f"Severity settings: {DEFAULT_SEVERITY}")
    print(f"Keep luminance: {keep_luminance}")
    print("-" * 60)

    for image_path in image_files:
        process_image(
            image_path,
            output_folder,
            keep_luminance=keep_luminance
        )

    print("-" * 60)
    print("Batch processing complete.")


if __name__ == "__main__":
    main()