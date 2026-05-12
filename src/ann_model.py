"""
ann_model.py

Neural network model for calibrated CVD perceptual confusion prediction.

The model predicts a scalar confusion score for an image patch.

Input:
    image_tensor:
        Shape [batch, 9, 32, 32]

        Channels:
            0-2: original RGB patch
            3-5: simulated RGB patch
            6-8: absolute difference RGB patch

    calibration_tensor:
        Shape [batch, 5]

        Values:
            cvd_type_id
            severity
            red_response
            green_response
            blue_response

Output:
    predicted_confusion:
        Shape [batch, 1]
        Value in [0, 1]
"""

import torch
import torch.nn as nn


class CVDConfusionCNN(nn.Module):
    """
    Small CNN regressor for CVD confusion prediction.

    The model has two branches:

    1. Image branch:
        Learns visual features from original/simulated/difference patches.

    2. Calibration branch:
        Learns how CVD type and calibration values affect confusion.

    The branches are fused and passed through fully connected layers.
    """

    def __init__(self) -> None:
        super().__init__()

        # ========================================================
        # Image branch
        # ========================================================
        #
        # Input shape:
        #   [batch, 9, 32, 32]
        #
        # Output after conv blocks:
        #   [batch, 64, 4, 4]
        #
        # Flattened:
        #   64 * 4 * 4 = 1024
        # ========================================================

        self.image_branch = nn.Sequential(
            nn.Conv2d(
                in_channels=9,
                out_channels=16,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),  # 32 -> 16

            nn.Conv2d(
                in_channels=16,
                out_channels=32,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),  # 16 -> 8

            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),  # 8 -> 4
        )

        self.image_feature_dim = 64 * 4 * 4

        self.image_head = nn.Sequential(
            nn.Linear(self.image_feature_dim, 128),
            nn.ReLU(),
            nn.Dropout(p=0.20),
        )

        # ========================================================
        # Calibration branch
        # ========================================================
        #
        # Input:
        #   [batch, 5]
        #
        # Output:
        #   [batch, 32]
        # ========================================================

        self.calibration_branch = nn.Sequential(
            nn.Linear(5, 32),
            nn.ReLU(),

            nn.Linear(32, 32),
            nn.ReLU(),
        )

        # ========================================================
        # Fusion/regression head
        # ========================================================
        #
        # image features:       128
        # calibration features:  32
        # total:                160
        # ========================================================

        self.regressor = nn.Sequential(
            nn.Linear(128 + 32, 64),
            nn.ReLU(),
            nn.Dropout(p=0.20),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        image_tensor: torch.Tensor,
        calibration_tensor: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass.

        Parameters
        ----------
        image_tensor:
            Tensor of shape [batch, 9, 32, 32].

        calibration_tensor:
            Tensor of shape [batch, 5].

        Returns
        -------
        prediction:
            Tensor of shape [batch, 1], values in [0, 1].
        """

        image_features = self.image_branch(image_tensor)

        image_features = image_features.view(
            image_features.size(0),
            -1,
        )

        image_features = self.image_head(image_features)

        calibration_features = self.calibration_branch(calibration_tensor)

        fused_features = torch.cat(
            [image_features, calibration_features],
            dim=1,
        )

        prediction = self.regressor(fused_features)

        return prediction


def count_parameters(model: nn.Module) -> int:
    """
    Count trainable model parameters.
    """
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def main() -> None:
    """
    Smoke test for the model.
    """
    model = CVDConfusionCNN()

    dummy_image = torch.randn(4, 9, 32, 32)
    dummy_calibration = torch.randn(4, 5)

    output = model(dummy_image, dummy_calibration)

    print()
    print("CVDConfusionCNN smoke test")
    print("==========================")
    print(model)
    print()
    print(f"Dummy image input shape: {dummy_image.shape}")
    print(f"Dummy calibration input shape: {dummy_calibration.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output values: {output.squeeze()}")
    print(f"Trainable parameters: {count_parameters(model):,}")
    print()


if __name__ == "__main__":
    main()