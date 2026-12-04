"""
IDRiD Segmentation Dataset downloader, loader, and augmentation pipeline.

Source archive (official IEEE ISBI 2018 IDRiD mirror on Zenodo):
    https://zenodo.org/api/records/17219542/files/A.%20Segmentation.zip/content

Class ordering matches official WFDENet (configs/_base_/datasets/idrid.py):
    0: EX (Hard Exudates)
    1: HE (Haemorrhages)
    2: SE (Soft Exudates)
    3: MA (Microaneurysms)

Note: IDRiD provides separate binary `.tif` masks per lesion class, allowing overlapping
multi-label lesion pixels (matching WFDENet's sigmoid multi-label formulation).
"""

import os
import glob
import zipfile
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.preprocessing import apply_fundus_clahe, normalize_fundus
from src.data.stress_test import (
    apply_stress_scenario,
    degrade_low_illumination,
    degrade_gaussian_noise,
    degrade_defocus_blur,
    degrade_low_resolution,
)

ZENODO_IDRID_SEG_URL = "https://zenodo.org/api/records/17219542/files/A.%20Segmentation.zip/content"

LESION_CLASSES = ["EX", "HE", "SE", "MA"]
LESION_FULL_NAMES = {
    "EX": "Hard Exudates",
    "HE": "Haemorrhages",
    "SE": "Soft Exudates",
    "MA": "Microaneurysms",
}
# Folder keywords & file suffix codes in official IDRiD A. Segmentation.zip
IDRID_CLASS_DIRS = {
    "EX": ("3. Hard Exudates", "_EX"),
    "HE": ("2. Haemorrhages", "_HE"),
    "SE": ("4. Soft Exudates", "_SE"),
    "MA": ("1. Microaneurysms", "_MA"),
}


def download_and_extract_idrid(data_dir: str) -> Path:
    """Download and extract IDRiD A. Segmentation.zip from Zenodo if not already present."""
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)

    # Check if already extracted
    existing = list(root.rglob("1. Original Images"))
    if existing:
        return existing[0].parent

    zip_path = root / "A_Segmentation.zip"
    if not zip_path.exists():
        print(f"[IDRiD] Downloading A. Segmentation.zip from Zenodo to {zip_path} ...")
        urllib.request.urlretrieve(ZENODO_IDRID_SEG_URL, str(zip_path))
        print(f"[IDRiD] Download complete ({zip_path.stat().st_size / 1e6:.1f} MB).")

    print(f"[IDRiD] Extracting {zip_path} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(root)

    found = list(root.rglob("1. Original Images"))
    if not found:
        raise FileNotFoundError(f"Could not locate '1. Original Images' inside {root}")
    return found[0].parent


def _find_split_dir(base: Path, keyword: str) -> Path:
    for p in base.iterdir():
        if p.is_dir() and keyword.lower() in p.name.lower():
            return p
    raise FileNotFoundError(f"Could not find directory matching '{keyword}' in {base}")


def discover_idrid_samples(seg_root: str, split: str = "train") -> List[Dict]:
    """
    Return list of sample dicts:
        {'id': 'IDRiD_01', 'image': Path, 'masks': {'EX': Path|None, 'HE': ..., 'SE': ..., 'MA': ...}}
    """
    root = Path(seg_root)
    if not (root / "1. Original Images").exists():
        found = list(root.rglob("1. Original Images"))
        if not found:
            raise FileNotFoundError(f"IDRiD '1. Original Images' not found under {root}")
        root = found[0].parent

    split_kw = "Training" if split == "train" else "Testing"
    img_dir = _find_split_dir(root / "1. Original Images", split_kw)
    gt_root = root / "2. All Segmentation Groundtruths"
    gt_split_dir = _find_split_dir(gt_root, split_kw)

    # Map class name -> folder path (exact full-name match to avoid 'ex' matching Soft Exudates)
    class_dirs: Dict[str, Optional[Path]] = {}
    for cls, (dir_kw, _) in IDRID_CLASS_DIRS.items():
        target_name = dir_kw.split(". ", 1)[1].lower()
        alt_name = target_name.replace("haemorrhages", "hemorrhages")
        matched = [
            p for p in gt_split_dir.iterdir()
            if p.is_dir() and (target_name in p.name.lower() or alt_name in p.name.lower())
        ]
        class_dirs[cls] = matched[0] if matched else None

    img_paths = sorted(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")) + list(img_dir.glob("*.tif")))
    samples = []
    for img_p in img_paths:
        stem = img_p.stem  # e.g., IDRiD_01
        masks: Dict[str, Optional[Path]] = {}
        for cls, (_, suffix) in IDRID_CLASS_DIRS.items():
            cdir = class_dirs.get(cls)
            mask_p = None
            if cdir is not None:
                candidates = list(cdir.glob(f"{stem}{suffix}.*"))
                if candidates:
                    mask_p = candidates[0]
            masks[cls] = mask_p
        samples.append({"id": stem, "image": img_p, "masks": masks})
    return samples


class IDRiDSegmentationDataset(Dataset):
    """
    PyTorch Dataset for IDRiD 4-class DR Lesion Segmentation (EX, HE, SE, MA).

    Supports:
      - Exact WFDENet resolution (1440x960) or faster training resolution (e.g. 768x512 / 960x640)
      - Optional LAB-CLAHE illumination-invariant preprocessing (WFDENet-Plus)
      - Training data augmentations (flips, 90-deg / small-angle rotations, random scale-crop,
        optional robustness-aware photometric/noise augmentations)
      - Deterministic stress-test degradations at evaluation time
    """

    def __init__(
        self,
        samples: List[Dict],
        image_size: Tuple[int, int] = (512, 768),  # (H, W)
        is_train: bool = True,
        use_clahe: bool = False,
        robust_aug: bool = False,
        stress_scenario: str = "clean",
    ):
        self.samples = samples
        self.image_size = image_size  # (H, W)
        self.is_train = is_train
        self.use_clahe = use_clahe
        self.robust_aug = robust_aug
        self.stress_scenario = stress_scenario

    def __len__(self) -> int:
        return len(self.samples)

    def _load_image_and_masks(self, sample: Dict) -> Tuple[np.ndarray, np.ndarray]:
        img_bgr = cv2.imread(str(sample["image"]), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise RuntimeError(f"Failed to read image: {sample['image']}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = img_rgb.shape[:2]

        target_h, target_w = self.image_size
        img_rgb = cv2.resize(img_rgb, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

        masks = np.zeros((4, target_h, target_w), dtype=np.float32)
        for idx, cls in enumerate(LESION_CLASSES):
            mp = sample["masks"].get(cls)
            if mp is not None and Path(mp).exists():
                m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                if m is None:
                    # Fallback via PIL for unusual TIFF encodings
                    from PIL import Image
                    m = np.array(Image.open(mp).convert("L"))
                m = cv2.resize(m, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
                masks[idx] = (m > 0).astype(np.float32)
        return img_rgb, masks

    def _augment(self, img: np.ndarray, masks: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # Random horizontal flip
        if np.random.rand() < 0.5:
            img = np.ascontiguousarray(img[:, ::-1, :])
            masks = np.ascontiguousarray(masks[:, :, ::-1])

        # Random vertical flip
        if np.random.rand() < 0.5:
            img = np.ascontiguousarray(img[::-1, :, :])
            masks = np.ascontiguousarray(masks[:, ::-1, :])

        # Random small rotation (-20 to +20 deg) and scale (0.9 to 1.1)
        if np.random.rand() < 0.7:
            h, w = img.shape[:2]
            angle = np.random.uniform(-20.0, 20.0)
            scale = np.random.uniform(0.9, 1.1)
            M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
            img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            for c in range(masks.shape[0]):
                masks[c] = cv2.warpAffine(
                    masks[c], M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
                )

        # Mild brightness/contrast jitter for all models
        if np.random.rand() < 0.5:
            alpha = np.random.uniform(0.85, 1.15)
            beta = np.random.uniform(-12.0, 12.0)
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        # Robustness-aware degradation augmentation (WFDENet-Plus training)
        if self.robust_aug and np.random.rand() < 0.4:
            choice = np.random.choice(["illum", "noise", "blur", "lowres"])
            if choice == "illum":
                g = np.random.uniform(1.3, 2.1)
                v = np.random.uniform(0.15, 0.45)
                img = degrade_low_illumination(img, gamma=g, vignette_strength=v)
            elif choice == "noise":
                s = np.random.uniform(6.0, 18.0)
                img = degrade_gaussian_noise(img, sigma=s, seed=int(np.random.randint(0, 100000)))
            elif choice == "blur":
                k = int(np.random.choice([3, 5, 7]))
                img = degrade_defocus_blur(img, ksize=k, sigma=np.random.uniform(0.8, 2.0))
            elif choice == "lowres":
                sc = np.random.uniform(0.3, 0.6)
                img = degrade_low_resolution(img, scale=sc)

        return img, masks

    def __getitem__(self, idx: int) -> Dict:
        sample = self.samples[idx]
        img_rgb, masks = self._load_image_and_masks(sample)

        if self.is_train:
            img_rgb, masks = self._augment(img_rgb, masks)
        elif self.stress_scenario != "clean":
            img_rgb = apply_stress_scenario(img_rgb, self.stress_scenario, seed=42 + idx)

        raw_rgb = img_rgb.copy()

        if self.use_clahe:
            img_rgb = apply_fundus_clahe(img_rgb)

        tensor_img = torch.from_numpy(normalize_fundus(img_rgb))
        tensor_mask = torch.from_numpy(masks)

        return {
            "id": sample["id"],
            "image": tensor_img,
            "mask": tensor_mask,
            "raw_rgb": raw_rgb,
        }
