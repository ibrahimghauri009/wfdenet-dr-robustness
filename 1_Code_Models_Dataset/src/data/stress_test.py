"""
Systematic Stress-Test / Failure-Case Generator for Retinal Fundus Segmentation.

Implements deterministic, clinically grounded image degradations to expose baseline
WFDENet failure regimes (required by Project Guidelines Sections 2 & 3.2):
  1. low_illumination : Gamma darkening (gamma=2.2) + uneven radial vignetting
  2. gaussian_noise   : Additive camera sensor shot/readout noise (sigma=20)
  3. defocus_blur     : Optical defocus / media opacity blur (Gaussian k=9, sigma=2.5)
  4. low_resolution   : 4x downsampling + bicubic upsampling (mobile/handheld camera regime)
  5. combined_hard    : Moderate illumination drop + sensor noise + mild blur (real-world clinic)
"""

from typing import Callable, Dict
import cv2
import numpy as np


def degrade_low_illumination(img_rgb: np.ndarray, gamma: float = 2.2, vignette_strength: float = 0.55) -> np.ndarray:
    """Simulate poor pupil dilation / underexposed fundus photography with uneven vignetting."""
    x = img_rgb.astype(np.float32) / 255.0
    x = np.power(np.clip(x, 0.0, 1.0), gamma)

    h, w = x.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = h / 2.0, w / 2.0
    dist = np.sqrt(((yy - cy) / cy) ** 2 + ((xx - cx) / cx) ** 2)
    vignette = np.clip(1.0 - vignette_strength * (dist ** 2), 0.2, 1.0)
    x = x * vignette[..., None]
    return np.clip(x * 255.0, 0, 255).astype(np.uint8)


def degrade_gaussian_noise(img_rgb: np.ndarray, sigma: float = 20.0, seed: int = 42) -> np.ndarray:
    """Simulate high-ISO camera sensor noise (corrupts Haar high-frequency subbands)."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma, size=img_rgb.shape).astype(np.float32)
    out = img_rgb.astype(np.float32) + noise
    return np.clip(out, 0, 255).astype(np.uint8)


def degrade_defocus_blur(img_rgb: np.ndarray, ksize: int = 9, sigma: float = 2.5) -> np.ndarray:
    """Simulate cataract / vitreous haze / optical defocus."""
    return cv2.GaussianBlur(img_rgb, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)


def degrade_low_resolution(img_rgb: np.ndarray, scale: float = 0.25) -> np.ndarray:
    """Simulate low-resolution handheld/mobile fundus cameras (erases tiny MA lesions)."""
    h, w = img_rgb.shape[:2]
    small = cv2.resize(img_rgb, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def degrade_combined_hard(img_rgb: np.ndarray, seed: int = 42) -> np.ndarray:
    """Real-world harsh clinical scenario: mild dimming + mild defocus + sensor noise."""
    x = degrade_low_illumination(img_rgb, gamma=1.7, vignette_strength=0.35)
    x = degrade_defocus_blur(x, ksize=5, sigma=1.2)
    x = degrade_gaussian_noise(x, sigma=12.0, seed=seed)
    return x


STRESS_SCENARIOS: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "clean": lambda img: img,
    "low_illumination": lambda img: degrade_low_illumination(img, gamma=2.2, vignette_strength=0.55),
    "gaussian_noise": lambda img: degrade_gaussian_noise(img, sigma=20.0, seed=42),
    "defocus_blur": lambda img: degrade_defocus_blur(img, ksize=9, sigma=2.5),
    "low_resolution": lambda img: degrade_low_resolution(img, scale=0.25),
    "combined_hard": lambda img: degrade_combined_hard(img, seed=42),
}


def apply_stress_scenario(img_rgb: np.ndarray, scenario: str, seed: int = 42) -> np.ndarray:
    if scenario == "clean":
        return img_rgb
    if scenario == "low_illumination":
        return degrade_low_illumination(img_rgb)
    if scenario == "gaussian_noise":
        return degrade_gaussian_noise(img_rgb, seed=seed)
    if scenario == "defocus_blur":
        return degrade_defocus_blur(img_rgb)
    if scenario == "low_resolution":
        return degrade_low_resolution(img_rgb)
    if scenario == "combined_hard":
        return degrade_combined_hard(img_rgb, seed=seed)
    raise ValueError(f"Unknown stress scenario: {scenario}. Choose from {list(STRESS_SCENARIOS.keys())}")
