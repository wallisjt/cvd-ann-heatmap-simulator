"""
cvd_engine.py

Core Color Vision Deficiency simulation engine.

This file contains reusable functions for simulating:
- protan / protanopia-style red-cone deficiency
- deutan / deuteranopia-style green-cone deficiency
- tritan / tritanopia-style blue-cone deficiency

The engine uses this pipeline:

OpenCV BGR image
-> RGB sRGB
-> linear RGB
-> CVD transform matrix
-> optional severity blend
-> sRGB
-> OpenCV BGR image

This keeps the simulation reusable for:
- batch testing
- GUI display
- webcam processing later
"""

import cv2
import numpy as np


# ============================================================
# sRGB <-> Linear RGB conversion
# ============================================================

def srgb_to_linear(img_srgb: np.ndarray) -> np.ndarray:
    """
    Convert sRGB values to linear RGB.

    Input:
        img_srgb: float image in range [0, 1]

    Output:
        linear RGB image in range [0, 1], before any later clipping
    """
    img_srgb = np.clip(img_srgb, 0.0, 1.0)

    return np.where(
        img_srgb <= 0.04045,
        img_srgb / 12.92,
        ((img_srgb + 0.055) / 1.055) ** 2.4
    )


def linear_to_srgb(img_linear: np.ndarray) -> np.ndarray:
    """
    Convert linear RGB values back to sRGB.

    Input:
        img_linear: float image, usually in range [0, 1]

    Output:
        sRGB image in range [0, 1]
    """
    img_linear = np.clip(img_linear, 0.0, 1.0)

    return np.where(
        img_linear <= 0.0031308,
        img_linear * 12.92,
        1.055 * (img_linear ** (1.0 / 2.4)) - 0.055
    )


# ============================================================
# CVD transform matrices
# ============================================================
#
# These are full-severity matrices commonly associated with
# Machado-style CVD simulation.
#
# Important:
# These matrices are meant to be applied to LINEAR RGB, not raw sRGB.
# ============================================================

CVD_MATRICES = {
    "protan": np.array([
        [0.152286, 1.052583, -0.204868],
        [0.114503, 0.786281,  0.099216],
        [-0.003882, -0.048116, 1.051998],
    ], dtype=np.float32),

    "deutan": np.array([
        [0.367322, 0.860646, -0.227968],
        [0.280085, 0.672501,  0.047413],
        [-0.011820, 0.042940, 0.968881],
    ], dtype=np.float32),

    "tritan": np.array([
        [1.255528, -0.076749, -0.178779],
        [-0.078411, 0.930809,  0.147602],
        [0.004733, 0.691367,  0.303900],
    ], dtype=np.float32),
}


# ============================================================
# Utility functions
# ============================================================

def validate_mode(mode: str) -> str:
    """
    Validate and normalize the CVD mode string.
    """
    mode = mode.lower().strip()

    aliases = {
        "protanopia": "protan",
        "protanomaly": "protan",
        "red": "protan",

        "deuteranopia": "deutan",
        "deuteranomaly": "deutan",
        "green": "deutan",

        "tritanopia": "tritan",
        "tritanomaly": "tritan",
        "blue": "tritan",
    }

    mode = aliases.get(mode, mode)

    if mode not in CVD_MATRICES:
        valid = ", ".join(CVD_MATRICES.keys())
        raise ValueError(f"Invalid mode '{mode}'. Valid modes are: {valid}")

    return mode


def bgr_uint8_to_rgb_float(image_bgr: np.ndarray) -> np.ndarray:
    """
    Convert OpenCV BGR uint8 image to RGB float image in [0, 1].
    """
    if image_bgr is None:
        raise ValueError("Input image is None.")

    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("Input image must be a 3-channel BGR image.")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_rgb = image_rgb.astype(np.float32) / 255.0

    return image_rgb


def rgb_float_to_bgr_uint8(image_rgb: np.ndarray) -> np.ndarray:
    """
    Convert RGB float image in [0, 1] to OpenCV BGR uint8 image.
    """
    image_rgb = np.clip(image_rgb, 0.0, 1.0)
    image_uint8 = (image_rgb * 255.0).round().astype(np.uint8)
    image_bgr = cv2.cvtColor(image_uint8, cv2.COLOR_RGB2BGR)

    return image_bgr


def preserve_luminance(original_linear: np.ndarray, simulated_linear: np.ndarray) -> np.ndarray:
    """
    Light luminance preservation.

    This keeps the simulated image from becoming unrealistically darker
    or brighter overall. It helps preserve object structure while still
    allowing hue relationships to collapse.

    Uses Rec.709 luminance coefficients.
    """
    y_original = (
        0.2126 * original_linear[..., 0]
        + 0.7152 * original_linear[..., 1]
        + 0.0722 * original_linear[..., 2]
    )

    y_simulated = (
        0.2126 * simulated_linear[..., 0]
        + 0.7152 * simulated_linear[..., 1]
        + 0.0722 * simulated_linear[..., 2]
    )

    scale = y_original / (y_simulated + 1e-6)

    # Prevent absurd amplification in very dark pixels
    scale = np.clip(scale, 0.25, 4.0)

    adjusted = simulated_linear * scale[..., None]

    return adjusted


# ============================================================
# Main simulation function
# ============================================================

def simulate_cvd(
    image_bgr: np.ndarray,
    mode: str = "protan",
    severity: float = 1.0,
    keep_luminance: bool = True,
) -> np.ndarray:
    """
    Simulate color vision deficiency.

    Parameters
    ----------
    image_bgr:
        OpenCV BGR uint8 image.

    mode:
        "protan", "deutan", or "tritan"

    severity:
        0.0 = original image
        1.0 = full CVD simulation

        For later GUI use, this can be connected to a slider.

    keep_luminance:
        If True, preserves brightness structure after the transform.

    Returns
    -------
    simulated_bgr:
        OpenCV BGR uint8 simulated image.
    """
    mode = validate_mode(mode)
    severity = float(np.clip(severity, 0.0, 1.0))

    # BGR uint8 -> RGB sRGB float
    rgb_srgb = bgr_uint8_to_rgb_float(image_bgr)

    # sRGB -> linear RGB
    rgb_linear = srgb_to_linear(rgb_srgb)

    # Get transform matrix
    matrix = CVD_MATRICES[mode]

    # Apply CVD transform in linear RGB
    simulated_linear = rgb_linear @ matrix.T

    # Optional luminance preservation
    if keep_luminance:
        simulated_linear = preserve_luminance(rgb_linear, simulated_linear)

    # Clip before converting back to display space
    simulated_linear = np.clip(simulated_linear, 0.0, 1.0)

    # linear RGB -> sRGB
    simulated_srgb = linear_to_srgb(simulated_linear)
    simulated_srgb = np.clip(simulated_srgb, 0.0, 1.0)

    # Severity blend
    final_srgb = (1.0 - severity) * rgb_srgb + severity * simulated_srgb

    # ------------------------------------------------------------
    # Small reference-matching warmth correction
    # ------------------------------------------------------------
    # Our custom transform tends to produce a slightly warmer/yellower
    # output than the DaltonLens reference. Since yellow is mostly red+green,
    # gently reduce red and green after blending.
    #
    # These values are intentionally small. The goal is not to remove yellow,
    # only to reduce excess yellow/olive cast.
    if mode == "protan":
        final_srgb[..., 0] *= 0.97  # red
        final_srgb[..., 1] *= 0.98  # green

    elif mode == "deutan":
        final_srgb[..., 0] *= 0.98  # red
        final_srgb[..., 1] *= 0.98  # green

    elif mode == "tritan":
        final_srgb[..., 0] *= 0.99  # red
        final_srgb[..., 1] *= 0.99  # green

    final_srgb = np.clip(final_srgb, 0.0, 1.0)

    # RGB float -> BGR uint8
    simulated_bgr = rgb_float_to_bgr_uint8(final_srgb)

    return simulated_bgr

# ============================================================
# Convenience function for all modes
# ============================================================

def simulate_custom_cvd(
    image_bgr: np.ndarray,
    red_response: float = 100.0,
    green_response: float = 100.0,
    blue_response: float = 100.0,
    keep_luminance: bool = True,
) -> np.ndarray:
    """
    Simulate a custom calibrated color vision deficiency response.

    This function uses behavioral response percentages such as:

        red_response   = 12
        green_response = 87
        blue_response  = 100

    These percentages are interpreted as approximate remaining sensitivity,
    not direct biological cone measurements.

    Lower red response increases the protan component.
    Lower green response increases the deutan component.
    Lower blue response increases the tritan component.

    The final image is built by blending:
        original image
        protan simulation
        deutan simulation
        tritan simulation

    Parameters
    ----------
    image_bgr:
        OpenCV BGR uint8 image.

    red_response:
        Red response percentage from 0 to 100.

    green_response:
        Green response percentage from 0 to 100.

    blue_response:
        Blue response percentage from 0 to 100.

    keep_luminance:
        If True, preserve luminance in the underlying CVD simulations.

    Returns
    -------
    custom_bgr:
        OpenCV BGR uint8 custom calibrated simulation.
    """

    # Clamp response values into valid range
    red_response = float(np.clip(red_response, 0.0, 100.0))
    green_response = float(np.clip(green_response, 0.0, 100.0))
    blue_response = float(np.clip(blue_response, 0.0, 100.0))

    # Convert response percentages into loss values
    red_loss = 1.0 - red_response / 100.0
    green_loss = 1.0 - green_response / 100.0
    blue_loss = 1.0 - blue_response / 100.0

    # Generate component simulations.
    # These use loss values as severity controls.
    protan_bgr = simulate_cvd(
        image_bgr,
        mode="protan",
        severity=1.0,
        keep_luminance=keep_luminance
    )

    deutan_bgr = simulate_cvd(
        image_bgr,
        mode="deutan",
        severity=1.0,
        keep_luminance=keep_luminance
    )

    tritan_bgr = simulate_cvd(
        image_bgr,
        mode="tritan",
        severity=1.0,
        keep_luminance=keep_luminance
    )

    # Work in float BGR for blending
    original = image_bgr.astype(np.float32) / 255.0
    protan = protan_bgr.astype(np.float32) / 255.0
    deutan = deutan_bgr.astype(np.float32) / 255.0
    tritan = tritan_bgr.astype(np.float32) / 255.0

    # Component weights are based on loss values.
    # If all responses are normal, return the original image.
    total_loss = red_loss + green_loss + blue_loss

    if total_loss < 1e-6:
        return image_bgr.copy()

    # Normalize loss values into blend weights.
    protan_weight = red_loss / total_loss
    deutan_weight = green_loss / total_loss
    tritan_weight = blue_loss / total_loss

    # Overall severity controls how far the final result moves from original.
    # This prevents small secondary losses from overpowering the image.
    overall_loss = np.clip(
        max(red_loss, green_loss, blue_loss),
        0.0,
        1.0
    )

    # Build weighted CVD target
    cvd_target = (
        protan_weight * protan
        + deutan_weight * deutan
        + tritan_weight * tritan
    )

    # Blend original toward weighted target
    custom = (1.0 - overall_loss) * original + overall_loss * cvd_target

    custom = np.clip(custom, 0.0, 1.0)
    custom_bgr = (custom * 255.0).round().astype(np.uint8)

    return custom_bgr

def simulate_all_modes(
    image_bgr: np.ndarray,
    severity: float = 1.0,
    keep_luminance: bool = True,
) -> dict:
    """
    Return simulations for all supported CVD modes.
    """
    return {
        "protan": simulate_cvd(image_bgr, "protan", severity, keep_luminance),
        "deutan": simulate_cvd(image_bgr, "deutan", severity, keep_luminance),
        "tritan": simulate_cvd(image_bgr, "tritan", severity, keep_luminance),
    }