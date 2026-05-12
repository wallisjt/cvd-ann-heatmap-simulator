"""
ann_train.py

Train the calibrated CVD confusion prediction ANN.

This script trains CVDConfusionCNN using the patch dataset created from:

    src/ann_dataset_generator.py
    src/ann_patch_dataset.py

Training target:
    Predict average confusion score for each image patch.

Input:
    image_tensor:
        [batch, 9, 32, 32]

    calibration_tensor:
        [batch, 5]

Output:
    predicted confusion score:
        [batch, 1]
"""

from pathlib import Path
import csv
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt

from ann_patch_dataset import CVDPatchDataset
from ann_model import CVDConfusionCNN, count_parameters


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = PROJECT_ROOT / "models" / "checkpoints"
OUTPUT_DIR = PROJECT_ROOT / "data" / "output" / "ann_training"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Training configuration
# ============================================================

SEED = 42

PATCH_SIZE = 32
STRIDE = 32

BATCH_SIZE = 256
NUM_EPOCHS = 40
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5

TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15

BEST_MODEL_PATH = MODEL_DIR / "cvd_confusion_cnn_best.pth"
LAST_MODEL_PATH = MODEL_DIR / "cvd_confusion_cnn_last.pth"

HISTORY_CSV_PATH = OUTPUT_DIR / "training_history.csv"
LOSS_PLOT_PATH = OUTPUT_DIR / "training_loss.png"


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed: int) -> None:
    """
    Make training more repeatable.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# Dataset splitting
# ============================================================

def split_dataset(dataset: CVDPatchDataset):
    """
    Split dataset into train, validation, and test subsets.
    """
    total_size = len(dataset)

    train_size = int(TRAIN_FRACTION * total_size)
    val_size = int(VAL_FRACTION * total_size)

    # Put any rounding leftovers into the test set.
    test_size = total_size - train_size - val_size

    generator = torch.Generator().manual_seed(SEED)

    train_dataset, val_dataset, test_dataset = random_split(
        dataset,
        [train_size, val_size, test_size],
        generator=generator,
    )

    return train_dataset, val_dataset, test_dataset


# ============================================================
# One epoch functions
# ============================================================

def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """
    Train for one epoch and return average training loss.
    """
    model.train()

    total_loss = 0.0
    total_samples = 0

    for image_tensor, calibration_tensor, target in dataloader:
        image_tensor = image_tensor.to(device)
        calibration_tensor = calibration_tensor.to(device)
        target = target.to(device)

        prediction = model(image_tensor, calibration_tensor)
        loss = loss_fn(prediction, target)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_size = image_tensor.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    average_loss = total_loss / total_samples

    return average_loss


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """
    Evaluate model.

    Returns:
        average MSE loss
        average MAE
    """
    model.eval()

    total_mse = 0.0
    total_mae = 0.0
    total_samples = 0

    with torch.no_grad():
        for image_tensor, calibration_tensor, target in dataloader:
            image_tensor = image_tensor.to(device)
            calibration_tensor = calibration_tensor.to(device)
            target = target.to(device)

            prediction = model(image_tensor, calibration_tensor)

            mse = loss_fn(prediction, target)
            mae = torch.mean(torch.abs(prediction - target))

            batch_size = image_tensor.size(0)
            total_mse += mse.item() * batch_size
            total_mae += mae.item() * batch_size
            total_samples += batch_size

    average_mse = total_mse / total_samples
    average_mae = total_mae / total_samples

    return average_mse, average_mae


# ============================================================
# Saving helpers
# ============================================================

def save_history_csv(history: list[dict]) -> None:
    """
    Save training history to CSV.
    """
    fieldnames = [
        "epoch",
        "train_mse",
        "val_mse",
        "val_mae",
    ]

    with open(HISTORY_CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in history:
            writer.writerow(row)


def save_loss_plot(history: list[dict]) -> None:
    """
    Save train/validation loss plot.
    """
    epochs = [row["epoch"] for row in history]
    train_mse = [row["train_mse"] for row in history]
    val_mse = [row["val_mse"] for row in history]

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_mse, label="Train MSE")
    plt.plot(epochs, val_mse, label="Validation MSE")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("CVD Confusion CNN Training Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(LOSS_PLOT_PATH, dpi=150)
    plt.close()


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_mse: float,
    val_mae: float,
) -> None:
    """
    Save model checkpoint.
    """
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_mse": val_mse,
        "val_mae": val_mae,
        "model_name": "CVDConfusionCNN",
        "patch_size": PATCH_SIZE,
        "stride": STRIDE,
    }

    torch.save(checkpoint, path)


# ============================================================
# Main training script
# ============================================================

def main() -> None:
    """
    Train the ANN model.
    """
    set_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    print()
    print("CVD Confusion ANN Training")
    print("=========================")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Device: {device}")
    print()

    dataset = CVDPatchDataset(
        patch_size=PATCH_SIZE,
        stride=STRIDE,
        min_target_keep=0.0,
    )

    train_dataset, val_dataset, test_dataset = split_dataset(dataset)

    print("Dataset:")
    print(f"  Total patches: {len(dataset)}")
    print(f"  Train patches: {len(train_dataset)}")
    print(f"  Val patches:   {len(val_dataset)}")
    print(f"  Test patches:  {len(test_dataset)}")
    print()

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )
    model = CVDConfusionCNN().to(device)

    print("Model:")
    print(f"  Trainable parameters: {count_parameters(model):,}")
    print()

    loss_fn = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    best_val_mse = float("inf")
    history = []

    print("Training:")
    print()

    for epoch in range(1, NUM_EPOCHS + 1):
        train_mse = train_one_epoch(
            model=model,
            dataloader=train_loader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            device=device,
        )

        val_mse, val_mae = evaluate(
            model=model,
            dataloader=val_loader,
            loss_fn=loss_fn,
            device=device,
        )

        history_row = {
            "epoch": epoch,
            "train_mse": train_mse,
            "val_mse": val_mse,
            "val_mae": val_mae,
        }

        history.append(history_row)

        print(
            f"Epoch {epoch:03d}/{NUM_EPOCHS} | "
            f"Train MSE: {train_mse:.6f} | "
            f"Val MSE: {val_mse:.6f} | "
            f"Val MAE: {val_mae:.6f}"
        )

        if val_mse < best_val_mse:
            best_val_mse = val_mse

            save_checkpoint(
                path=BEST_MODEL_PATH,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                val_mse=val_mse,
                val_mae=val_mae,
            )

    # Save final checkpoint after all epochs.
    final_val_mse, final_val_mae = evaluate(
        model=model,
        dataloader=val_loader,
        loss_fn=loss_fn,
        device=device,
    )

    save_checkpoint(
        path=LAST_MODEL_PATH,
        model=model,
        optimizer=optimizer,
        epoch=NUM_EPOCHS,
        val_mse=final_val_mse,
        val_mae=final_val_mae,
    )

    save_history_csv(history)
    save_loss_plot(history)

    # Load best model for final test evaluation.
    best_checkpoint = torch.load(BEST_MODEL_PATH, map_location=device)
    model.load_state_dict(best_checkpoint["model_state_dict"])

    test_mse, test_mae = evaluate(
        model=model,
        dataloader=test_loader,
        loss_fn=loss_fn,
        device=device,
    )

    print()
    print("Training complete.")
    print("==================")
    print(f"Best validation MSE: {best_val_mse:.6f}")
    print(f"Test MSE:            {test_mse:.6f}")
    print(f"Test MAE:            {test_mae:.6f}")
    print()
    print(f"Best model saved to: {BEST_MODEL_PATH}")
    print(f"Last model saved to: {LAST_MODEL_PATH}")
    print(f"History CSV saved to: {HISTORY_CSV_PATH}")
    print(f"Loss plot saved to: {LOSS_PLOT_PATH}")
    print()


if __name__ == "__main__":
    main()