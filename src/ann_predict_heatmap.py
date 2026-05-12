"""
ann_predict_heatmap.py

Use a trained CVDConfusionCNN model to predict a confusion heatmap
for a full input image.

This script:
    1. Loads an image from data/input.
    2. Runs the real CVD simulator.
    3. Splits the image into patches.
    4. Predicts a confusion score per patch.
    5. Reconstructs a full-image heatmap.
    6. Saves predicted heatmap and overlay.

This is the first step toward adding an "Analyze Confusion" button
to the GUI.
"""

from pathlib import Path
import argparse

import cv2
import numpy as np
import torch

from cvd_engine import simulate_cvd, simulate_custom_cvd
from ann_model import CVDConfusionCNN
from ann_patch_dataset import make_image_tensor


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = PROJECT_ROOT / "data" / "input"
OUTPUT_DIR = PROJECT_ROOT / "data" / "output" / "ann_predictions"
MODEL_PATH = PROJECT_ROOT / "models" / "checkpoints" / "cvd_confusion_cnn_best.pth"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CVD profile helpers
# ============================================================

def get_profile(profile_name: str) -> dict:
    """
    Return a profile dictionary matching the training metadata format.

    Supported profile names:
        protan
        deutan
        tritan
        jacob
    """
    profile_name = profile_name.lower().strip()

    if profile_name == "protan":
        return {
            "name": "protan_standard",
            "cvd_type": "protan",
            "severity": 1.00,
            "red_response": 1.00,
            "green_response": 1.00,
            "blue_response": 1.00,
        }

    if profile_name == "deutan":
        return {
            "name": "deutan_standard",
            "cvd_type": "deutan",
            "severity": 0.90,
            "red_response": 1.00,
            "green_response": 1.00,
            "blue_response": 1.00,
        }

    if profile_name == "tritan":
        return {
            "name": "tritan_standard",
            "cvd_type": "tritan",
            "severity": 0.45,
            "red_response": 1.00,
            "green_response": 1.00,
            "blue_response": 1.00,
        }

    if profile_name == "jacob":
        return {
            "name": "jacob_custom_R12_G87_B100",
            "cvd_type": "custom",
            "severity": 1.00,
            "red_response": 0.12,
            "green_response": 0.87,
            "blue_response": 1.00,
        }

    raise ValueError(
        f"Unknown profile '{profile_name}'. "
        "Use: protan, deutan, tritan, or jacob."
    )


def cvd_type_to_id(cvd_type: str) -> int:
    """
    Encode CVD type the same way as ann_patch_dataset.py.
    """
    mapping = {
        "protan": 0,
        "deutan": 1,
        "tritan": 2,
        "custom": 3,
    }

    return mapping[cvd_type]


def make_calibration_tensor_from_profile(profile: dict, device: torch.device) -> torch.Tensor:
    """
    Convert a profile dictionary into model calibration tensor.

    Shape:
        [1, 5]
    """
    calibration = np.array(
        [
            float(cvd_type_to_id(profile["cvd_type"])),
            float(profile["severity"]),
            float(profile["red_response"]),
            float(profile["green_response"]),
            float(profile["blue_response"]),
        ],
        dtype=np.float32,
    )

    tensor = torch.from_numpy(calibration).unsqueeze(0).to(device)

    return tensor


def simulate_image(image_bgr: np.ndarray, profile: dict) -> np.ndarray:
    """
    Simulate image using the same engine as dataset generation.
    """
    cvd_type = profile["cvd_type"]

    if cvd_type in ["protan", "deutan", "tritan"]:
        return simulate_cvd(
            image_bgr=image_bgr,
            mode=cvd_type,
            severity=float(profile["severity"]),
            keep_luminance=True,
        )

    if cvd_type == "custom":
        return simulate_custom_cvd(
            image_bgr=image_bgr,
            red_response=float(profile["red_response"]) * 100.0,
            green_response=float(profile["green_response"]) * 100.0,
            blue_response=float(profile["blue_response"]) * 100.0,
            keep_luminance=True,
        )

    raise ValueError(f"Unknown cvd_type: {cvd_type}")


# ============================================================
# Visualization helpers
# ============================================================

def normalize_map(map_float: np.ndarray) -> np.ndarray:
    """
    Normalize map to [0, 1].
    """
    map_float = map_float.astype(np.float32)

    min_val = float(np.min(map_float))
    max_val = float(np.max(map_float))

    if max_val - min_val < 1e-8:
        return np.zeros_like(map_float, dtype=np.float32)

    return ((map_float - min_val) / (max_val - min_val)).astype(np.float32)


def to_uint8(map_float: np.ndarray) -> np.ndarray:
    """
    Convert [0, 1] float map to uint8.
    """
    return (np.clip(map_float, 0.0, 1.0) * 255.0).astype(np.uint8)


def create_overlay(image_bgr: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """
    Create heatmap overlay on original image.
    """
    heatmap_uint8 = to_uint8(heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(
        image_bgr,
        1.0 - alpha,
        heatmap_color,
        alpha,
        0,
    )

    return overlay


# ============================================================
# Model loading
# ============================================================

def load_model(device: torch.device) -> CVDConfusionCNN:
    """
    Load trained model checkpoint.
    """
    model = CVDConfusionCNN().to(device)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model


# ============================================================
# Prediction
# ============================================================

def predict_heatmap(
    model: CVDConfusionCNN,
    original_bgr: np.ndarray,
    simulated_bgr: np.ndarray,
    profile: dict,
    patch_size: int = 32,
    stride: int = 32,
    device: torch.device | None = None,
) -> np.ndarray:
    """
    Predict a full-image heatmap by scanning over patches.

    For now this uses non-overlapping patches by default.

    Output:
        heatmap in range [0, 1], same height/width as image.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    height, width = original_bgr.shape[:2]

    heatmap_sum = np.zeros((height, width), dtype=np.float32)
    heatmap_count = np.zeros((height, width), dtype=np.float32)

    calibration_tensor = make_calibration_tensor_from_profile(
        profile=profile,
        device=device,
    )

    with torch.no_grad():
        for y in range(0, height - patch_size + 1, stride):
            for x in range(0, width - patch_size + 1, stride):
                original_patch = original_bgr[
                    y:y + patch_size,
                    x:x + patch_size,
                ]

                simulated_patch = simulated_bgr[
                    y:y + patch_size,
                    x:x + patch_size,
                ]

                image_tensor = make_image_tensor(
                    original_bgr=original_patch,
                    simulated_bgr=simulated_patch,
                )

                image_tensor = image_tensor.unsqueeze(0).to(device)

                prediction = model(
                    image_tensor,
                    calibration_tensor,
                )

                score = float(prediction.item())

                heatmap_sum[
                    y:y + patch_size,
                    x:x + patch_size,
                ] += score

                heatmap_count[
                    y:y + patch_size,
                    x:x + patch_size,
                ] += 1.0

    # Avoid division by zero.
    valid_mask = heatmap_count > 0
    heatmap = np.zeros_like(heatmap_sum, dtype=np.float32)
    heatmap[valid_mask] = heatmap_sum[valid_mask] / heatmap_count[valid_mask]

    # Fill any border pixels that were not covered because image dimensions
    # may not be exact multiples of patch_size.
    if not np.all(valid_mask):
        heatmap = cv2.resize(
            heatmap,
            (width, height),
            interpolation=cv2.INTER_LINEAR,
        )

        heatmap = cv2.GaussianBlur(heatmap, (9, 9), 0)

        # Do not normalize every prediction to full contrast.
        # The model already predicts values in [0, 1].
        # Normalizing here can exaggerate weak confusion regions.
        return np.clip(heatmap, 0.0, 1.0).astype(np.float32)

# ============================================================
# Main
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Image filename inside data/input, for example TestIMG_ColorGrid.png",
    )

    parser.add_argument(
        "--profile",
        type=str,
        default="jacob",
        choices=["protan", "deutan", "tritan", "jacob"],
        help="CVD profile to use.",
    )

    parser.add_argument(
        "--patch-size",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--stride",
        type=int,
        default=32,
    )

    args = parser.parse_args()

    image_path = INPUT_DIR / args.image

    if not image_path.exists():
        raise FileNotFoundError(f"Could not find image: {image_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print()
    print("ANN Heatmap Prediction")
    print("======================")
    print(f"Image:   {image_path}")
    print(f"Profile: {args.profile}")
    print(f"Device:  {device}")
    print(f"Model:   {MODEL_PATH}")
    print()

    profile = get_profile(args.profile)

    original_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

    if original_bgr is None:
        raise ValueError(f"Could not read image: {image_path}")

    simulated_bgr = simulate_image(
        image_bgr=original_bgr,
        profile=profile,
    )

    model = load_model(device)

    predicted_heatmap = predict_heatmap(
        model=model,
        original_bgr=original_bgr,
        simulated_bgr=simulated_bgr,
        profile=profile,
        patch_size=args.patch_size,
        stride=args.stride,
        device=device,
    )

    overlay_bgr = create_overlay(
        image_bgr=original_bgr,
        heatmap=predicted_heatmap,
        alpha=0.35,
    )

    stem = image_path.stem
    profile_name = profile["name"]

    heatmap_path = OUTPUT_DIR / f"{stem}_{profile_name}_predicted_heatmap.png"
    overlay_path = OUTPUT_DIR / f"{stem}_{profile_name}_predicted_overlay.png"
    simulated_path = OUTPUT_DIR / f"{stem}_{profile_name}_simulated.png"

    cv2.imwrite(str(heatmap_path), to_uint8(predicted_heatmap))
    cv2.imwrite(str(overlay_path), overlay_bgr)
    cv2.imwrite(str(simulated_path), simulated_bgr)

    print("Saved:")
    print(f"  Simulated: {simulated_path}")
    print(f"  Heatmap:   {heatmap_path}")
    print(f"  Overlay:   {overlay_path}")
    print()


if __name__ == "__main__":
    main()