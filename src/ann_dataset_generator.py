"""
ann_dataset_generator.py

Generates ANN training targets for the calibrated CVD confusion prediction project.

This script uses:

Input images:
    data/input/

Generated ANN dataset outputs:
    data/output/ann_generated/

For each input image and each CVD profile, this script saves:
    1. Original image copy
    2. Simulated CVD image
    3. Target confusion heatmap
    4. Human-viewable heatmap overlay
    5. Metadata JSON file

The goal is to create labels that an ANN can later learn to predict.
"""

from pathlib import Path
import json

import cv2
import numpy as np

from cvd_engine import simulate_cvd, simulate_custom_cvd


# ============================================================
# Project paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Your existing CV project input folder
INPUT_IMAGE_DIR = PROJECT_ROOT / "data" / "input"

# Use your existing output folder, but keep ANN files separated
ANN_OUTPUT_DIR = PROJECT_ROOT / "data" / "output" / "ann_generated"

ORIGINAL_DIR = ANN_OUTPUT_DIR / "original"
SIMULATED_DIR = ANN_OUTPUT_DIR / "simulated"
TARGET_MAP_DIR = ANN_OUTPUT_DIR / "target_maps"
OVERLAY_DIR = ANN_OUTPUT_DIR / "overlays"
METADATA_DIR = ANN_OUTPUT_DIR / "metadata"


# ============================================================
# CVD profiles
# ============================================================

DEFAULT_PROFILES = [
    {
        "name": "protan_standard",
        "cvd_type": "protan",
        "severity": 1.00,
        "red_response": 1.00,
        "green_response": 1.00,
        "blue_response": 1.00,
    },
    {
        "name": "deutan_standard",
        "cvd_type": "deutan",
        "severity": 0.90,
        "red_response": 1.00,
        "green_response": 1.00,
        "blue_response": 1.00,
    },
    {
        "name": "tritan_standard",
        "cvd_type": "tritan",
        "severity": 0.45,
        "red_response": 1.00,
        "green_response": 1.00,
        "blue_response": 1.00,
    },
    {
        "name": "jacob_custom_R12_G87_B100",
        "cvd_type": "custom",
        "severity": 1.00,
        "red_response": 0.12,
        "green_response": 0.87,
        "blue_response": 1.00,
    },
]


# ============================================================
# Basic utility functions
# ============================================================

def ensure_output_dirs() -> None:
    """
    Create all ANN output folders if they do not already exist.
    """
    for folder in [
        ORIGINAL_DIR,
        SIMULATED_DIR,
        TARGET_MAP_DIR,
        OVERLAY_DIR,
        METADATA_DIR,
    ]:
        folder.mkdir(parents=True, exist_ok=True)


def read_image_bgr(image_path: Path) -> np.ndarray:
    """
    Read an image using OpenCV.

    OpenCV loads color images in BGR order, not RGB.

    Parameters
    ----------
    image_path:
        Path to the image file.

    Returns
    -------
    image_bgr:
        Image as a NumPy array in BGR channel order.
    """
    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

    if image_bgr is None:
        raise ValueError(f"Could not read image: {image_path}")

    return image_bgr


def normalize_01(image: np.ndarray) -> np.ndarray:
    """
    Convert an image from uint8 range [0, 255] to float32 range [0, 1].
    """
    return image.astype(np.float32) / 255.0


def to_uint8(image_01: np.ndarray) -> np.ndarray:
    """
    Convert a float image in range [0, 1] back to uint8 range [0, 255].
    """
    image_01 = np.clip(image_01, 0.0, 1.0)
    return (image_01 * 255.0).astype(np.uint8)


# ============================================================
# CVD simulation adapter
# ============================================================

def simulate_cvd_with_existing_engine(
    image_bgr: np.ndarray,
    profile: dict,
) -> np.ndarray:
    """
    Simulate CVD using the real cvd_engine.py functions.

    Standard profiles:
        protan
        deutan
        tritan

    Custom profile:
        uses red_response, green_response, blue_response

    Parameters
    ----------
    image_bgr:
        Original OpenCV BGR uint8 image.

    profile:
        Dictionary containing:
            cvd_type
            severity
            red_response
            green_response
            blue_response

    Returns
    -------
    simulated_bgr:
        Simulated OpenCV BGR uint8 image.
    """

    cvd_type = profile["cvd_type"]

    if cvd_type in ["protan", "deutan", "tritan"]:
        simulated_bgr = simulate_cvd(
            image_bgr=image_bgr,
            mode=cvd_type,
            severity=float(profile["severity"]),
            keep_luminance=True,
        )

    elif cvd_type == "custom":
        # cvd_engine.py expects custom response values as percentages from 0 to 100.
        # The profile stores them as 0.0 to 1.0, so we multiply by 100 here.
        simulated_bgr = simulate_custom_cvd(
            image_bgr=image_bgr,
            red_response=float(profile["red_response"]) * 100.0,
            green_response=float(profile["green_response"]) * 100.0,
            blue_response=float(profile["blue_response"]) * 100.0,
            keep_luminance=True,
        )

    else:
        raise ValueError(f"Unknown cvd_type: {cvd_type}")

    return simulated_bgr


# ============================================================
# Confusion target map generation
# ============================================================

def compute_color_shift_map(
    original_bgr: np.ndarray,
    simulated_bgr: np.ndarray,
) -> np.ndarray:
    """
    Compute how much each pixel changed after CVD simulation.

    This captures appearance change.

    High value:
        The simulated pixel is very different from the original pixel.

    Low value:
        The simulated pixel stayed close to the original pixel.

    Returns
    -------
    color_shift:
        Grayscale float32 map in range [0, 1].
    """
    original = normalize_01(original_bgr)
    simulated = normalize_01(simulated_bgr)

    diff = np.abs(original - simulated)

    color_shift = np.mean(diff, axis=2)

    return np.clip(color_shift, 0.0, 1.0).astype(np.float32)


def compute_luminance_image(image_bgr: np.ndarray) -> np.ndarray:
    """
    Compute approximate luminance from a BGR image.

    OpenCV channel order:
        B, G, R

    Luminance approximation:
        Y = 0.114 B + 0.587 G + 0.299 R

    Returns
    -------
    luminance:
        Float32 grayscale image in range [0, 1].
    """
    image = normalize_01(image_bgr)

    b = image[:, :, 0]
    g = image[:, :, 1]
    r = image[:, :, 2]

    luminance = 0.114 * b + 0.587 * g + 0.299 * r

    return luminance.astype(np.float32)


def safe_normalize_map(map_float: np.ndarray) -> np.ndarray:
    """
    Normalize a map to range [0, 1].

    This avoids weird behavior when the map is completely flat.
    For example, if all values are zero, normal OpenCV normalization
    can give unhelpful results.

    Parameters
    ----------
    map_float:
        Input floating-point map.

    Returns
    -------
    normalized:
        Float32 map in range [0, 1].
    """
    map_float = map_float.astype(np.float32)

    min_val = float(np.min(map_float))
    max_val = float(np.max(map_float))

    if max_val - min_val < 1e-8:
        return np.zeros_like(map_float, dtype=np.float32)

    normalized = (map_float - min_val) / (max_val - min_val)

    return normalized.astype(np.float32)


def compute_local_contrast_map(
    image_bgr: np.ndarray,
    blur_size: int = 15,
) -> np.ndarray:
    """
    Estimate local luminance contrast.

    Idea:
        A pixel has local contrast if it differs from its nearby neighborhood.

    This is a simple but useful approximation.

    Parameters
    ----------
    image_bgr:
        Input image in BGR format.

    blur_size:
        Gaussian blur kernel size.
        Must be odd.
        Larger values compare each pixel to a wider neighborhood.

    Returns
    -------
    contrast:
        Float32 map in range [0, 1].
    """
    if blur_size % 2 == 0:
        blur_size += 1

    luminance = compute_luminance_image(image_bgr)

    local_mean = cv2.GaussianBlur(luminance, (blur_size, blur_size), 0)

    contrast = np.abs(luminance - local_mean)

    return safe_normalize_map(contrast)


def compute_contrast_loss_map(
    original_bgr: np.ndarray,
    simulated_bgr: np.ndarray,
) -> np.ndarray:
    """
    Compute where local contrast is reduced after CVD simulation.

    This is one of the most important target ingredients.

    High value:
        The original image had local visual contrast,
        but the simulated image lost some of that contrast.

    Returns
    -------
    contrast_loss:
        Float32 map in range [0, 1].
    """
    original_contrast = compute_local_contrast_map(original_bgr)
    simulated_contrast = compute_local_contrast_map(simulated_bgr)

    contrast_loss = original_contrast - simulated_contrast

    # Only lost contrast matters here.
    # If contrast increases after simulation, it is not a confusion warning.
    contrast_loss = np.maximum(contrast_loss, 0.0)

    return safe_normalize_map(contrast_loss)


def compute_edge_strength(image_bgr: np.ndarray) -> np.ndarray:
    """
    Compute approximate edge strength using Sobel gradients.

    Returns
    -------
    edge_strength:
        Float32 map in range [0, 1].
    """
    luminance = compute_luminance_image(image_bgr)

    grad_x = cv2.Sobel(luminance, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(luminance, cv2.CV_32F, 0, 1, ksize=3)

    edge_strength = np.sqrt(grad_x ** 2 + grad_y ** 2)

    return safe_normalize_map(edge_strength)


def compute_edge_loss_map(
    original_bgr: np.ndarray,
    simulated_bgr: np.ndarray,
) -> np.ndarray:
    """
    Estimate where edges become weaker after CVD simulation.

    High value:
        The original image had an edge that became weaker in the simulated image.

    Returns
    -------
    edge_loss:
        Float32 map in range [0, 1].
    """
    original_edges = compute_edge_strength(original_bgr)
    simulated_edges = compute_edge_strength(simulated_bgr)

    edge_loss = original_edges - simulated_edges
    edge_loss = np.maximum(edge_loss, 0.0)

    return safe_normalize_map(edge_loss)


def compute_saturation_loss_map(
    original_bgr: np.ndarray,
    simulated_bgr: np.ndarray,
) -> np.ndarray:
    """
    Estimate where saturation is reduced after CVD simulation.

    Saturation loss may indicate colors becoming duller and less distinguishable.

    Returns
    -------
    sat_loss:
        Float32 map in range [0, 1].
    """
    original_hsv = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    simulated_hsv = cv2.cvtColor(simulated_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)

    original_sat = original_hsv[:, :, 1] / 255.0
    simulated_sat = simulated_hsv[:, :, 1] / 255.0

    sat_loss = original_sat - simulated_sat
    sat_loss = np.maximum(sat_loss, 0.0)

    return safe_normalize_map(sat_loss)


def compute_confusion_target_map(
    original_bgr: np.ndarray,
    simulated_bgr: np.ndarray,
) -> np.ndarray:
    """
    Build the final target confusion map.

    This target map is the label that the ANN will later learn to predict.

    Current weighted formula:

        confusion =
            0.35 * color_shift
          + 0.35 * contrast_loss
          + 0.20 * edge_loss
          + 0.10 * saturation_loss

    Interpretation:
        0.0 = likely low confusion
        1.0 = likely high confusion

    Returns
    -------
    confusion:
        Float32 map in range [0, 1].
    """
    color_shift = compute_color_shift_map(original_bgr, simulated_bgr)
    contrast_loss = compute_contrast_loss_map(original_bgr, simulated_bgr)
    edge_loss = compute_edge_loss_map(original_bgr, simulated_bgr)
    saturation_loss = compute_saturation_loss_map(original_bgr, simulated_bgr)

    confusion = (
        0.40 * color_shift
        + 0.45 * contrast_loss
        + 0.05 * edge_loss
        + 0.10 * saturation_loss
    )

    # Smooth slightly so the target is less noisy.
    confusion = cv2.GaussianBlur(confusion, (9, 9), 0)

    return safe_normalize_map(confusion)


def create_heatmap_overlay(
    original_bgr: np.ndarray,
    confusion_map: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """
    Create a color heatmap overlay for human inspection.

    The actual ANN target is saved as a grayscale image.
    This overlay is just to help us see whether the target map makes sense.

    Parameters
    ----------
    original_bgr:
        Original image.

    confusion_map:
        Float32 confusion map in range [0, 1].

    alpha:
        Heatmap transparency amount.

    Returns
    -------
    overlay_bgr:
        Original image blended with color heatmap.
    """
    heatmap_uint8 = to_uint8(confusion_map)

    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    overlay_bgr = cv2.addWeighted(
        original_bgr,
        1.0 - alpha,
        heatmap_color,
        alpha,
        0,
    )

    return overlay_bgr


# ============================================================
# Saving generated examples
# ============================================================

def save_generated_example(
    original_bgr: np.ndarray,
    simulated_bgr: np.ndarray,
    confusion_map: np.ndarray,
    overlay_bgr: np.ndarray,
    source_image_path: Path,
    profile: dict,
) -> None:
    """
    Save one generated ANN dataset example.

    Each source image/profile pair gets its own:
        original copy
        simulated image
        target heatmap
        overlay
        metadata json
    """
    image_stem = source_image_path.stem
    profile_name = profile["name"]

    example_name = f"{image_stem}_{profile_name}"

    original_path = ORIGINAL_DIR / f"{example_name}_original.png"
    simulated_path = SIMULATED_DIR / f"{example_name}_simulated.png"
    target_path = TARGET_MAP_DIR / f"{example_name}_target.png"
    overlay_path = OVERLAY_DIR / f"{example_name}_overlay.png"
    metadata_path = METADATA_DIR / f"{example_name}.json"

    cv2.imwrite(str(original_path), original_bgr)
    cv2.imwrite(str(simulated_path), simulated_bgr)
    cv2.imwrite(str(target_path), to_uint8(confusion_map))
    cv2.imwrite(str(overlay_path), overlay_bgr)

    metadata = {
        "example_name": example_name,
        "source_image_name": source_image_path.name,
        "source_image_path": str(source_image_path),
        "original_path": str(original_path),
        "simulated_path": str(simulated_path),
        "target_map_path": str(target_path),
        "overlay_path": str(overlay_path),
        "cvd_type": profile["cvd_type"],
        "profile_name": profile["name"],
        "severity": profile["severity"],
        "red_response": profile["red_response"],
        "green_response": profile["green_response"],
        "blue_response": profile["blue_response"],
        "target_type": "combined_confusion_score",
        "target_weights": {
            "color_shift": 0.40,
            "contrast_loss": 0.45,
            "edge_loss": 0.05,
            "saturation_loss": 0.10,
        },
        "notes": (
            "Target map generated from color shift, local contrast loss, "
            "edge loss, and saturation loss between original and simulated images."
        ),
    }

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)


# ============================================================
# Main dataset generation
# ============================================================

def get_input_image_paths() -> list[Path]:
    """
    Find all usable image files in data/input.
    """
    image_extensions = [
        "*.jpg",
        "*.jpeg",
        "*.png",
        "*.bmp",
        "*.tif",
        "*.tiff",
    ]

    image_paths: list[Path] = []

    for extension in image_extensions:
        image_paths.extend(INPUT_IMAGE_DIR.glob(extension))

    return sorted(image_paths)


def generate_dataset() -> None:
    """
    Generate ANN dataset examples for every image in data/input
    and every CVD profile in DEFAULT_PROFILES.
    """
    ensure_output_dirs()

    image_paths = get_input_image_paths()

    if not image_paths:
        print()
        print("No images found.")
        print(f"Input folder checked: {INPUT_IMAGE_DIR}")
        print()
        print("Put .jpg, .jpeg, .png, .bmp, .tif, or .tiff images in:")
        print(INPUT_IMAGE_DIR)
        print()
        return

    print()
    print("ANN Dataset Generation")
    print("======================")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Input folder: {INPUT_IMAGE_DIR}")
    print(f"Output folder: {ANN_OUTPUT_DIR}")
    print(f"Found {len(image_paths)} input image(s).")
    print()

    total_examples = 0

    for image_index, image_path in enumerate(image_paths, start=1):
        print(f"[{image_index}/{len(image_paths)}] Processing image: {image_path.name}")

        original_bgr = read_image_bgr(image_path)

        for profile in DEFAULT_PROFILES:
            print(f"    Generating profile: {profile['name']}")

            simulated_bgr = simulate_cvd_with_existing_engine(
                image_bgr=original_bgr,
                profile=profile,
            )

            confusion_map = compute_confusion_target_map(
                original_bgr=original_bgr,
                simulated_bgr=simulated_bgr,
            )

            overlay_bgr = create_heatmap_overlay(
                original_bgr=original_bgr,
                confusion_map=confusion_map,
                alpha=0.45,
            )

            save_generated_example(
                original_bgr=original_bgr,
                simulated_bgr=simulated_bgr,
                confusion_map=confusion_map,
                overlay_bgr=overlay_bgr,
                source_image_path=image_path,
                profile=profile,
            )

            total_examples += 1

        print()

    print("Done.")
    print(f"Generated {total_examples} ANN example(s).")
    print()
    print("Check overlays here:")
    print(OVERLAY_DIR)
    print()


if __name__ == "__main__":
    generate_dataset()