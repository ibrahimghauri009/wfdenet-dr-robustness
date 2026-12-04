"""
Retinal fundus preprocessing utilities.

Provides:
  - Standard WFDENet normalization (mean=[116.513, 56.437, 16.309], std=[80.206, 41.232, 13.293])
  - Illumination-Invariant Retinal Enhancement (CLAHE in LAB + subtle green-channel local contrast
    preservation) used in WFDENet-Plus to stabilize wavelet frequency amplitudes under low-light,
    vignetting, and low-contrast imaging conditions.
"""

import cv2
import numpy as np

# Exact RGB mean/std from official WFDENet config (configs/_base_/models/wfdenet_b1.py)
WFDENET_MEAN = np.array([116.513, 56.437, 16.309], dtype=np.float32)
WFDENET_STD = np.array([80.206, 41.232, 13.293], dtype=np.float32)


def apply_fundus_clahe(
    img_rgb: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple = (8, 8),
    fov_threshold: int = 10,
) -> np.ndarray:
    """
    Apply illumination-invariant LAB-CLAHE restricted to the retinal field of view (FOV)
    so black border padding is not amplified into noise.

    Args:
        img_rgb: uint8 RGB image (H, W, 3)
    Returns:
        Enhanced uint8 RGB image (H, W, 3)
    """
    if img_rgb.dtype != np.uint8:
        img_rgb = np.clip(img_rgb, 0, 255).astype(np.uint8)

    # Estimate circular retinal FOV mask to avoid boosting dark background noise
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    fov_mask = (gray > fov_threshold).astype(np.uint8)

    # CLAHE on L channel in LAB color space
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enh = clahe.apply(l_ch)
    lab_enh = cv2.merge((l_enh, a_ch, b_ch))
    rgb_enh = cv2.cvtColor(lab_enh, cv2.COLOR_LAB2RGB)

    # Blend enhanced FOV with original black background
    out = np.where(fov_mask[..., None] > 0, rgb_enh, img_rgb)
    return out.astype(np.uint8)


def normalize_fundus(img_rgb: np.ndarray) -> np.ndarray:
    """Normalize RGB uint8 image using official WFDENet statistics -> (C, H, W) float32."""
    x = img_rgb.astype(np.float32)
    x = (x - WFDENET_MEAN[None, None, :]) / WFDENET_STD[None, None, :]
    return np.transpose(x, (2, 0, 1)).astype(np.float32)
