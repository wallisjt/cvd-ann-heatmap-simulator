"""
ann_patch_dataset.py

PyTorch Dataset for the calibrated CVD confusion prediction ANN.

This dataset reads the generated examples created by:

    src/ann_dataset_generator.py

Each generated example contains:
    - original image
    - simulated image
    - target confusion heatmap
    - metadata JSON

This dataset breaks those images into patches and returns:

    image_tensor:
        stacked original patch, simulated patch, and difference patch

    calibration_tensor:
        numeric profile/calibration information

    target:
        average confusion score for that patch
"""

from pathlib import Path
import json
from typing import Optional

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


# ============================================================
# Project paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ANN_OUTPUT_DIR = PROJECT_ROOT / "data" / "output" / "ann_generated"
METADATA_DIR = ANN_OUTPUT_DIR / "metadata"


# ============================================================
# CVD type encoding
# ============================================================

CVD_TYPE_TO_ID = {
    "protan": 0,
    "deutan": 1,
    "tritan": 2,
    "custom": 3,
}


# ============================================================
# Utility functions
# ============================================================

def read_bgr_image(path: str | Path) -> np.ndarray:
    """
    Read a BGR image as uint8.
    """
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError(f"Could not read image: {path}")

    return image


def read_grayscale_image(path: str | Path) -> np.ndarray:
    """
    Read a grayscale image as uint8.
    """
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise ValueError(f"Could not read grayscale image: {path}")

    return image


def bgr_to_rgb_float(image_bgr: np.ndarray) -> np.ndarray:
    """
    Convert BGR uint8 image to RGB float32 image in [0, 1].
    """
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_rgb = image_rgb.astype(np.float32) / 255.0

    return image_rgb


def gray_to_float(image_gray: np.ndarray) -> np.ndarray:
    """
    Convert grayscale uint8 image to float32 map in [0, 1].
    """
    return image_gray.astype(np.float32) / 255.0


def make_image_tensor(
    original_bgr: np.ndarray,
    simulated_bgr: np.ndarray,
) -> torch.Tensor:
    """
    Build the image tensor used by the ANN.

    Channels:
        0-2: original RGB patch
        3-5: simulated RGB patch
        6-8: absolute difference RGB patch

    Output shape:
        [9, H, W]
    """
    original_rgb = bgr_to_rgb_float(original_bgr)
    simulated_rgb = bgr_to_rgb_float(simulated_bgr)

    difference_rgb = np.abs(original_rgb - simulated_rgb)

    stacked = np.concatenate(
        [original_rgb, simulated_rgb, difference_rgb],
        axis=2,
    )

    # Convert from HWC to CHW for PyTorch.
    tensor = torch.from_numpy(stacked).permute(2, 0, 1).float()

    return tensor


def make_calibration_tensor(metadata: dict) -> torch.Tensor:
    """
    Convert metadata into a numeric calibration/profile tensor.

    Layout:
        [cvd_type_id, severity, red_response, green_response, blue_response]

    Values:
        cvd_type_id:
            protan = 0
            deutan = 1
            tritan = 2
            custom = 3

        severity:
            0 to 1

        response values:
            stored in the metadata as 0 to 1
    """
    cvd_type = metadata["cvd_type"]
    cvd_type_id = CVD_TYPE_TO_ID[cvd_type]

    calibration = np.array(
        [
            float(cvd_type_id),
            float(metadata["severity"]),
            float(metadata["red_response"]),
            float(metadata["green_response"]),
            float(metadata["blue_response"]),
        ],
        dtype=np.float32,
    )

    return torch.from_numpy(calibration)


# ============================================================
# Dataset class
# ============================================================

class CVDPatchDataset(Dataset):
    """
    Patch-level dataset for ANN confusion prediction.

    This version precomputes all patch tensors once during initialization.

    That is much faster for repeated training epochs because __getitem__()
    no longer has to crop images, convert color spaces, or build tensors
    every time a sample is requested.
    """

    def __init__(
        self,
        metadata_dir: str | Path = METADATA_DIR,
        patch_size: int = 32,
        stride: Optional[int] = None,
        min_target_keep: float = 0.0,
        precompute: bool = True,
    ) -> None:
        self.metadata_dir = Path(metadata_dir)
        self.patch_size = int(patch_size)
        self.stride = int(stride) if stride is not None else int(patch_size)
        self.min_target_keep = float(min_target_keep)
        self.precompute = bool(precompute)

        self.examples = self._load_metadata_files()
        self.patch_index = self._build_patch_index()

        if not self.patch_index:
            raise RuntimeError(
                "No patches were created. Check metadata paths, image sizes, "
                "patch_size, stride, and min_target_keep."
            )

        if self.precompute:
            self.image_tensors, self.calibration_tensors, self.targets = (
                self._precompute_patch_tensors()
            )

    def _load_metadata_files(self) -> list[dict]:
        """
        Load all metadata JSON files.
        """
        metadata_paths = sorted(self.metadata_dir.glob("*.json"))

        if not metadata_paths:
            raise FileNotFoundError(f"No metadata JSON files found in: {self.metadata_dir}")

        examples = []

        for path in metadata_paths:
            with open(path, "r", encoding="utf-8") as f:
                metadata = json.load(f)

            metadata["_metadata_path"] = str(path)
            examples.append(metadata)

        return examples

    def _build_patch_index(self) -> list[dict]:
        """
        Build an index of every usable patch in the dataset.

        We store:
            example index
            x coordinate
            y coordinate
            target mean
        """
        patch_index = []

        for example_idx, metadata in enumerate(self.examples):
            target_map = read_grayscale_image(metadata["target_map_path"])
            target_float = gray_to_float(target_map)

            height, width = target_float.shape

            for y in range(0, height - self.patch_size + 1, self.stride):
                for x in range(0, width - self.patch_size + 1, self.stride):
                    patch_target = target_float[
                        y:y + self.patch_size,
                        x:x + self.patch_size,
                    ]

                    target_mean = float(np.mean(patch_target))

                    if target_mean < self.min_target_keep:
                        continue

                    patch_index.append(
                        {
                            "example_idx": example_idx,
                            "x": x,
                            "y": y,
                            "target": target_mean,
                        }
                    )

        return patch_index

    def _precompute_patch_tensors(self):
        """
        Build every patch tensor once and store it in memory.
        """
        print()
        print("Precomputing patch tensors...")
        print(f"  Number of patches: {len(self.patch_index)}")

        # Load each full image only once.
        image_cache = {}

        for example_idx, metadata in enumerate(self.examples):
            image_cache[example_idx] = {
                "original_bgr": read_bgr_image(metadata["original_path"]),
                "simulated_bgr": read_bgr_image(metadata["simulated_path"]),
                "calibration": make_calibration_tensor(metadata),
            }

        image_tensors = []
        calibration_tensors = []
        targets = []

        for patch_info in self.patch_index:
            example_idx = patch_info["example_idx"]
            x = patch_info["x"]
            y = patch_info["y"]

            cached = image_cache[example_idx]

            original_bgr = cached["original_bgr"]
            simulated_bgr = cached["simulated_bgr"]

            original_patch = original_bgr[
                y:y + self.patch_size,
                x:x + self.patch_size,
            ]

            simulated_patch = simulated_bgr[
                y:y + self.patch_size,
                x:x + self.patch_size,
            ]

            image_tensor = make_image_tensor(
                original_bgr=original_patch,
                simulated_bgr=simulated_patch,
            )

            calibration_tensor = cached["calibration"]

            target = torch.tensor(
                [patch_info["target"]],
                dtype=torch.float32,
            )

            image_tensors.append(image_tensor)
            calibration_tensors.append(calibration_tensor)
            targets.append(target)

        image_tensors = torch.stack(image_tensors, dim=0)
        calibration_tensors = torch.stack(calibration_tensors, dim=0)
        targets = torch.stack(targets, dim=0)

        print("  Done.")
        print(f"  image_tensors:       {image_tensors.shape}")
        print(f"  calibration_tensors: {calibration_tensors.shape}")
        print(f"  targets:             {targets.shape}")
        print()

        return image_tensors, calibration_tensors, targets

    def __len__(self) -> int:
        return len(self.patch_index)

    def __getitem__(self, index: int):
        """
        Return one patch sample.
        """
        if self.precompute:
            return (
                self.image_tensors[index],
                self.calibration_tensors[index],
                self.targets[index],
            )

        # Fallback non-precomputed path.
        patch_info = self.patch_index[index]
        metadata = self.examples[patch_info["example_idx"]]

        x = patch_info["x"]
        y = patch_info["y"]

        original_bgr = read_bgr_image(metadata["original_path"])
        simulated_bgr = read_bgr_image(metadata["simulated_path"])

        original_patch = original_bgr[
            y:y + self.patch_size,
            x:x + self.patch_size,
        ]

        simulated_patch = simulated_bgr[
            y:y + self.patch_size,
            x:x + self.patch_size,
        ]

        image_tensor = make_image_tensor(
            original_bgr=original_patch,
            simulated_bgr=simulated_patch,
        )

        calibration_tensor = make_calibration_tensor(metadata)

        target = torch.tensor(
            [patch_info["target"]],
            dtype=torch.float32,
        )

        return image_tensor, calibration_tensor, target


# ============================================================
# Smoke test
# ============================================================

def main() -> None:
    """
    Quick test to make sure the dataset loads correctly.
    """
    dataset = CVDPatchDataset(
        metadata_dir=METADATA_DIR,
        patch_size=32,
        stride=32,
        min_target_keep=0.0,
    )

    print()
    print("CVDPatchDataset smoke test")
    print("==========================")
    print(f"Metadata folder: {METADATA_DIR}")
    print(f"Number of generated image examples: {len(dataset.examples)}")
    print(f"Number of patches: {len(dataset)}")

    image_tensor, calibration_tensor, target = dataset[0]

    print()
    print("First sample:")
    print(f"image_tensor shape: {image_tensor.shape}")
    print(f"calibration_tensor shape: {calibration_tensor.shape}")
    print(f"calibration_tensor: {calibration_tensor}")
    print(f"target shape: {target.shape}")
    print(f"target value: {target.item():.4f}")
    print()


if __name__ == "__main__":
    main()