"""
kaggle_image_pipeline.py

Download image datasets from Kaggle, import selected images into data/input,
regenerate ANN target maps, and optionally retrain the ANN.

This script is meant for the calibrated CVD CV/ANN project.

Example usage:

    python src/kaggle_image_pipeline.py ^
        --datasets "alxmamaev/flowers-recognition" ^
        --limit 100 ^
        --clean-generated ^
        --generate ^
        --train

You can pass multiple Kaggle datasets:

    python src/kaggle_image_pipeline.py ^
        --datasets "alxmamaev/flowers-recognition" "puneet6060/intel-image-classification" ^
        --limit 150 ^
        --clean-generated ^
        --generate ^
        --train
"""

from pathlib import Path
import argparse
import random
import shutil
import subprocess
import sys
import zipfile

import cv2


# ============================================================
# Project paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_INPUT_DIR = PROJECT_ROOT / "data" / "input"
DOWNLOADED_DATASETS_DIR = PROJECT_ROOT / "data" / "downloaded_datasets"
ANN_GENERATED_DIR = PROJECT_ROOT / "data" / "output" / "ann_generated"

ANN_DATASET_GENERATOR = PROJECT_ROOT / "src" / "ann_dataset_generator.py"
ANN_TRAIN = PROJECT_ROOT / "src" / "ann_train.py"


VALID_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}


# ============================================================
# Kaggle helpers
# ============================================================

def safe_dataset_folder_name(dataset_slug: str) -> str:
    """
    Convert a Kaggle dataset slug into a folder-safe name.

    Example:
        alxmamaev/flowers-recognition
        becomes
        alxmamaev__flowers-recognition
    """
    return dataset_slug.replace("/", "__").replace("\\", "__")


def run_command(command: list[str], cwd: Path | None = None) -> None:
    """
    Run a shell command and raise an error if it fails.
    """
    print()
    print("Running command:")
    print(" ".join(command))
    print()

    completed = subprocess.run(
        command,
        cwd=str(cwd) if cwd is not None else None,
    )

    if completed.returncode != 0:
        raise RuntimeError(
            f"Command failed with return code {completed.returncode}:\n"
            f"{' '.join(command)}"
        )


def download_kaggle_dataset(dataset_slug: str) -> Path:
    """
    Download and unzip one Kaggle dataset.

    Returns:
        dataset_output_dir
    """
    DOWNLOADED_DATASETS_DIR.mkdir(parents=True, exist_ok=True)

    dataset_folder = safe_dataset_folder_name(dataset_slug)
    dataset_output_dir = DOWNLOADED_DATASETS_DIR / dataset_folder
    dataset_output_dir.mkdir(parents=True, exist_ok=True)

    print()
    print("Downloading Kaggle dataset")
    print("==========================")
    print(f"Dataset: {dataset_slug}")
    print(f"Output:  {dataset_output_dir}")

    command = [
        "kaggle",
        "datasets",
        "download",
        "-d",
        dataset_slug,
        "-p",
        str(dataset_output_dir),
    ]

    run_command(command)

    # Unzip all zip files in the dataset folder.
    zip_paths = list(dataset_output_dir.glob("*.zip"))

    if not zip_paths:
        print("No zip files found after download. Dataset may already be extracted.")
        return dataset_output_dir

    for zip_path in zip_paths:
        print(f"Unzipping: {zip_path.name}")

        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(dataset_output_dir)

        # Keep the zip? Usually no. Delete to save space.
        zip_path.unlink()

    return dataset_output_dir


# ============================================================
# Image import helpers
# ============================================================

def find_images(source_dir: Path) -> list[Path]:
    """
    Recursively find image files in a folder.
    """
    image_paths = []

    for path in source_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS:
            image_paths.append(path)

    return sorted(image_paths)


def resize_if_needed(image, max_side: int):
    """
    Resize image so the largest side is at most max_side.
    """
    height, width = image.shape[:2]
    largest_side = max(height, width)

    if largest_side <= max_side:
        return image

    scale = max_side / largest_side

    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA,
    )

    return resized


def make_safe_image_name(source_path: Path, index: int, prefix: str) -> str:
    """
    Create a safe JPG filename for data/input.
    """
    stem = source_path.stem

    safe_stem = "".join(
        char if char.isalnum() or char in ["-", "_"] else "_"
        for char in stem
    )

    return f"{prefix}_{index:04d}_{safe_stem}.jpg"


def import_images_from_folder(
    source_dir: Path,
    limit: int,
    max_side: int,
    seed: int,
    prefix: str,
) -> int:
    """
    Import images from a source folder into data/input.

    Returns:
        imported_count
    """
    DATA_INPUT_DIR.mkdir(parents=True, exist_ok=True)

    image_paths = find_images(source_dir)

    if not image_paths:
        print(f"No images found in: {source_dir}")
        return 0

    random.seed(seed)
    random.shuffle(image_paths)

    selected_paths = image_paths[:limit]

    print()
    print("Importing images")
    print("================")
    print(f"Source folder: {source_dir}")
    print(f"Images found:  {len(image_paths)}")
    print(f"Import limit:  {limit}")
    print(f"Output folder: {DATA_INPUT_DIR}")
    print()

    imported_count = 0

    for index, image_path in enumerate(selected_paths, start=1):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

        if image is None:
            print(f"Skipping unreadable image: {image_path}")
            continue

        image = resize_if_needed(image, max_side=max_side)

        output_name = make_safe_image_name(
            source_path=image_path,
            index=index,
            prefix=prefix,
        )

        output_path = DATA_INPUT_DIR / output_name

        # Avoid overwriting if the script is run more than once.
        counter = 1
        final_output_path = output_path

        while final_output_path.exists():
            final_output_path = DATA_INPUT_DIR / (
                f"{output_path.stem}_{counter}.jpg"
            )
            counter += 1

        success = cv2.imwrite(
            str(final_output_path),
            image,
            [int(cv2.IMWRITE_JPEG_QUALITY), 92],
        )

        if success:
            imported_count += 1
            print(f"Imported: {final_output_path.name}")
        else:
            print(f"Failed to save: {final_output_path}")

    print()
    print(f"Imported {imported_count} image(s).")
    print()

    return imported_count


# ============================================================
# ANN pipeline helpers
# ============================================================

def clean_ann_generated() -> None:
    """
    Delete old ANN generated target files.
    """
    if ANN_GENERATED_DIR.exists():
        print()
        print("Cleaning old ANN generated files")
        print("================================")
        print(f"Deleting: {ANN_GENERATED_DIR}")
        shutil.rmtree(ANN_GENERATED_DIR)
    else:
        print()
        print("No existing ANN generated folder to clean.")


def regenerate_ann_dataset() -> None:
    """
    Run ann_dataset_generator.py.
    """
    print()
    print("Regenerating ANN dataset")
    print("========================")
    run_command(
        [sys.executable, str(ANN_DATASET_GENERATOR)],
        cwd=PROJECT_ROOT,
    )


def train_ann_model() -> None:
    """
    Run ann_train.py.
    """
    print()
    print("Training ANN model")
    print("==================")
    run_command(
        [sys.executable, str(ANN_TRAIN)],
        cwd=PROJECT_ROOT,
    )


# ============================================================
# Main
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--datasets",
        nargs="*",
        default=[],
        help=(
            "Kaggle dataset slugs to download, for example "
            "\"alxmamaev/flowers-recognition\"."
        ),
    )

    parser.add_argument(
        "--source-folder",
        type=str,
        default=None,
        help=(
            "Optional local folder of already-downloaded images to import. "
            "This is useful if you manually downloaded a dataset."
        ),
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help=(
            "Maximum number of images to import per dataset/source folder."
        ),
    )

    parser.add_argument(
        "--max-side",
        type=int,
        default=900,
        help=(
            "Resize imported images so the largest side is at most this many pixels."
        ),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for selecting images.",
    )

    parser.add_argument(
        "--clean-generated",
        action="store_true",
        help="Delete data/output/ann_generated before regenerating targets.",
    )

    parser.add_argument(
        "--generate",
        action="store_true",
        help="Run src/ann_dataset_generator.py after importing images.",
    )

    parser.add_argument(
        "--train",
        action="store_true",
        help="Run src/ann_train.py after generating the dataset.",
    )

    args = parser.parse_args()

    print()
    print("Kaggle Image Pipeline for CVD ANN")
    print("=================================")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Data input:   {DATA_INPUT_DIR}")
    print()

    total_imported = 0

    # Download and import Kaggle datasets.
    for dataset_index, dataset_slug in enumerate(args.datasets, start=1):
        dataset_dir = download_kaggle_dataset(dataset_slug)

        prefix = f"kaggle{dataset_index:02d}"

        imported_count = import_images_from_folder(
            source_dir=dataset_dir,
            limit=args.limit,
            max_side=args.max_side,
            seed=args.seed,
            prefix=prefix,
        )

        total_imported += imported_count

    # Import from local source folder if provided.
    if args.source_folder is not None:
        source_dir = Path(args.source_folder)

        if not source_dir.exists():
            raise FileNotFoundError(f"Source folder does not exist: {source_dir}")

        imported_count = import_images_from_folder(
            source_dir=source_dir,
            limit=args.limit,
            max_side=args.max_side,
            seed=args.seed,
            prefix="local",
        )

        total_imported += imported_count

    print()
    print("Import summary")
    print("==============")
    print(f"Total imported images: {total_imported}")
    print()

    if args.clean_generated:
        clean_ann_generated()

    if args.generate:
        regenerate_ann_dataset()

    if args.train:
        train_ann_model()

    print()
    print("Pipeline complete.")
    print()


if __name__ == "__main__":
    main()