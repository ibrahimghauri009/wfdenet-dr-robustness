"""
Evaluation metrics and qualitative visualization tools for DR lesion segmentation.

Matches the exact global evaluation formulation of official WFDENet
(mmseg/evaluation/metrics/iou_and_dice.py & aupr.py):
  - Global per-class IoU and Dice at probability threshold = 0.5
  - Global per-class AUPR (Area Under Precision-Recall curve across 11 thresholds [0.0..1.0],
    plus optional high-res 51-point AUPR)
  - Mean mIoU, mDice, mAUPR averaged over the 4 lesion classes: EX, HE, SE, MA
"""

from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import torch
from sklearn.metrics import auc
import matplotlib.pyplot as plt

from src.data.idrid_dataset import LESION_CLASSES

# Distinct RGB colors for overlay visualization
LESION_COLORS = {
    "EX": (255, 220, 0),    # Bright Yellow — Hard Exudates
    "HE": (255, 50, 50),    # Red — Haemorrhages
    "SE": (0, 220, 255),    # Cyan — Soft Exudates
    "MA": (255, 0, 255),    # Magenta — Microaneurysms
}


class LesionSegmentationMeter:
    """Accumulates global pixel counts across an evaluation split for IoU, Dice, and AUPR."""

    def __init__(self, num_classes: int = 4, threshold: float = 0.5, aupr_thresholds: int = 11):
        self.num_classes = num_classes
        self.threshold = threshold
        self.threshs = np.linspace(0.0, 1.0, aupr_thresholds)
        self.reset()

    def reset(self):
        self.inter = np.zeros(self.num_classes, dtype=np.float64)
        self.union = np.zeros(self.num_classes, dtype=np.float64)
        self.pred_area = np.zeros(self.num_classes, dtype=np.float64)
        self.gt_area = np.zeros(self.num_classes, dtype=np.float64)

        t_n = len(self.threshs)
        self.p_total = np.zeros((t_n, self.num_classes), dtype=np.float64)
        self.tp_total = np.zeros((t_n, self.num_classes), dtype=np.float64)
        self.fn_total = np.zeros((t_n, self.num_classes), dtype=np.float64)

    @torch.no_grad()
    def update(self, logits: torch.Tensor, target: torch.Tensor):
        """
        Args:
            logits: (B, C, H, W) raw model logits
            target: (B, C, H, W) binary ground truth {0, 1}
        """
        probs = torch.sigmoid(logits).detach().cpu()
        gt = (target.detach().cpu() > 0.5)

        pred_bin = probs > self.threshold
        for c in range(self.num_classes):
            pc = pred_bin[:, c]
            gc = gt[:, c]
            inter = torch.sum(pc & gc).item()
            pa = torch.sum(pc).item()
            ga = torch.sum(gc).item()
            self.inter[c] += inter
            self.pred_area[c] += pa
            self.gt_area[c] += ga
            self.union[c] += (pa + ga - inter)

        for ti, th in enumerate(self.threshs):
            pb = probs > th
            for c in range(self.num_classes):
                pc = pb[:, c]
                gc = gt[:, c]
                tp = torch.sum(pc & gc).item()
                p = torch.sum(pc).item()
                g = torch.sum(gc).item()
                self.tp_total[ti, c] += tp
                self.p_total[ti, c] += p
                self.fn_total[ti, c] += (g - tp)

    def compute(self) -> Dict[str, float]:
        results: Dict[str, float] = {}
        ious, dices, auprs = [], [], []

        with np.errstate(divide="ignore", invalid="ignore"):
            ppv = np.nan_to_num(self.tp_total / self.p_total, nan=1.0)
            rec = np.nan_to_num(self.tp_total / (self.tp_total + self.fn_total), nan=0.0)

        for c, cls in enumerate(LESION_CLASSES[: self.num_classes]):
            iou = (self.inter[c] / self.union[c]) * 100.0 if self.union[c] > 0 else 0.0
            denom = self.pred_area[c] + self.gt_area[c]
            dice = (2.0 * self.inter[c] / denom) * 100.0 if denom > 0 else 0.0
            # Sort by recall ascending for sklearn auc stability
            order = np.argsort(rec[:, c])
            aupr = auc(rec[order, c], ppv[order, c]) * 100.0

            results[f"IoU_{cls}"] = round(float(iou), 2)
            results[f"Dice_{cls}"] = round(float(dice), 2)
            results[f"AUPR_{cls}"] = round(float(aupr), 2)
            ious.append(iou)
            dices.append(dice)
            auprs.append(aupr)

        results["mIoU"] = round(float(np.mean(ious)), 2)
        results["mDice"] = round(float(np.mean(dices)), 2)
        results["mAUPR"] = round(float(np.mean(auprs)), 2)
        return results


def render_lesion_overlay(
    img_rgb: np.ndarray,
    masks: np.ndarray,
    alpha: float = 0.55,
    dilate_ma: bool = True,
) -> np.ndarray:
    """
    Overlay 4-channel binary lesion masks onto an RGB fundus image.
    Optionally dilates tiny MA dots by 1px for clearer visual inspection.
    """
    overlay = img_rgb.astype(np.float32).copy()
    for idx, cls in enumerate(LESION_CLASSES):
        m = (masks[idx] > 0.5).astype(np.uint8)
        if dilate_ma and cls == "MA" and m.sum() > 0:
            m = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=1)
        color = np.array(LESION_COLORS[cls], dtype=np.float32)
        mask_bool = m > 0
        overlay[mask_bool] = (1.0 - alpha) * overlay[mask_bool] + alpha * color
    return np.clip(overlay, 0, 255).astype(np.uint8)


def save_comparison_figure(
    raw_rgb: np.ndarray,
    gt_masks: np.ndarray,
    base_probs: np.ndarray,
    imp_probs: np.ndarray,
    save_path: str,
    title: str = "",
    threshold: float = 0.5,
):
    """Save a 4-panel visual comparison: Input | Ground Truth | Baseline | WFDENet-Plus."""
    gt_vis = render_lesion_overlay(raw_rgb, gt_masks)
    base_vis = render_lesion_overlay(raw_rgb, (base_probs > threshold).astype(np.float32))
    imp_vis = render_lesion_overlay(raw_rgb, (imp_probs > threshold).astype(np.float32))

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    panels = [
        (raw_rgb, "Input Image"),
        (gt_vis, "Ground Truth (EX/HE/SE/MA)"),
        (base_vis, "Baseline WFDENet"),
        (imp_vis, "Improved WFDENet-Plus"),
    ]
    for ax, (im, lbl) in zip(axes, panels):
        ax.imshow(im)
        ax.set_title(lbl, fontsize=11, fontweight="bold")
        ax.axis("off")

    if title:
        fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
