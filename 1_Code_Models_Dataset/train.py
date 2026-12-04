"""
Training script for Baseline WFDENet and Improved WFDENet-Plus (with ablation variants).

Usage examples:
    # 1. Baseline WFDENet
    python train.py --variant baseline --data_dir data/idrid --epochs 80 --batch_size 4

    # 2. Improved WFDENet-Plus (full)
    python train.py --variant improved_full --data_dir data/idrid --epochs 80 --batch_size 4

    # 3. Ablation variants:
    python train.py --variant ablation_clahe --data_dir data/idrid --epochs 80
    python train.py --variant ablation_arch --data_dir data/idrid --epochs 80
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.baseline.wfdenet import WFDENet, BinaryDiceLoss
from src.improved.wfdenet_plus import WFDENetPlus, FocalTverskyBoundaryLoss
from src.data.idrid_dataset import (
    download_and_extract_idrid,
    discover_idrid_samples,
    IDRiDSegmentationDataset,
)
from src.eval.metrics import LesionSegmentationMeter


VARIANT_CONFIGS = {
    "baseline": dict(
        model_type="baseline",
        use_clahe=False,
        use_adaptive_ccfam=False,
        use_multiscale_lfb=False,
        use_ftb_loss=False,
        robust_aug=False,
    ),
    "ablation_clahe": dict(
        model_type="improved",
        use_clahe=True,
        use_adaptive_ccfam=False,
        use_multiscale_lfb=False,
        use_ftb_loss=False,
        robust_aug=True,
    ),
    "ablation_arch": dict(
        model_type="improved",
        use_clahe=True,
        use_adaptive_ccfam=True,
        use_multiscale_lfb=True,
        use_ftb_loss=False,
        robust_aug=True,
    ),
    "improved_full": dict(
        model_type="improved",
        use_clahe=True,
        use_adaptive_ccfam=True,
        use_multiscale_lfb=True,
        use_ftb_loss=True,
        robust_aug=True,
    ),
}


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model_and_loss(cfg: dict, pretrained_backbone: bool = True):
    if cfg["model_type"] == "baseline":
        model = WFDENet(num_classes=4, channels=64, pretrained_backbone=pretrained_backbone)
    else:
        model = WFDENetPlus(
            num_classes=4,
            channels=64,
            pretrained_backbone=pretrained_backbone,
            use_adaptive_ccfam=cfg["use_adaptive_ccfam"],
            use_multiscale_lfb=cfg["use_multiscale_lfb"],
        )

    if cfg["use_ftb_loss"]:
        criterion = FocalTverskyBoundaryLoss(
            alpha=0.35,
            beta=0.65,
            gamma=1.25,
            class_weights=(1.0, 1.2, 1.2, 2.0),
            boundary_weight=0.25,
            aux_weight=0.4,
        )
    else:
        criterion = BinaryDiceLoss(eps=1e-5, aux_weight=0.4)

    return model, criterion


@torch.no_grad()
def evaluate_loader(model, loader, device):
    model.eval()
    meter = LesionSegmentationMeter(num_classes=4, threshold=0.5, aupr_thresholds=11)
    for batch in loader:
        imgs = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        logits = model(imgs, return_aux=False)
        meter.update(logits, masks)
    return meter.compute()


def train(args):
    set_seed(args.seed)
    cfg = VARIANT_CONFIGS[args.variant]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[Train] Variant={args.variant} | Device={device} | Size=({args.height}x{args.width}) | Epochs={args.epochs}")

    seg_root = download_and_extract_idrid(args.data_dir)
    train_samples = discover_idrid_samples(str(seg_root), split="train")
    test_samples = discover_idrid_samples(str(seg_root), split="test")
    print(f"[Data] Found {len(train_samples)} train images, {len(test_samples)} test images.")

    train_ds = IDRiDSegmentationDataset(
        train_samples,
        image_size=(args.height, args.width),
        is_train=True,
        use_clahe=cfg["use_clahe"],
        robust_aug=cfg["robust_aug"],
    )
    val_ds = IDRiDSegmentationDataset(
        test_samples,
        image_size=(args.height, args.width),
        is_train=False,
        use_clahe=cfg["use_clahe"],
        stress_scenario="clean",
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=len(train_ds) >= args.batch_size,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    model, criterion = build_model_and_loss(cfg, pretrained_backbone=not args.no_pretrained)
    model = model.to(device)
    criterion = criterion.to(device)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[Model] Parameters: {n_params:.2f} M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    use_amp = torch.cuda.is_available() and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out_dir = Path(args.output_dir) / args.variant
    out_dir.mkdir(parents=True, exist_ok=True)

    best_score = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0

        for batch in train_loader:
            imgs = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(imgs, return_aux=True)
                loss = criterion(outputs, masks)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()

        scheduler.step()
        avg_loss = running_loss / max(1, len(train_loader))
        dt = time.time() - t0

        should_eval = (epoch % args.eval_every == 0) or (epoch == args.epochs)
        if should_eval:
            metrics = evaluate_loader(model, val_loader, device)
            score = 0.5 * metrics["mDice"] + 0.5 * metrics["mAUPR"]
            record = {"epoch": epoch, "loss": round(avg_loss, 4), "lr": optimizer.param_groups[0]["lr"], **metrics}
            history.append(record)
            print(
                f"Epoch {epoch:03d}/{args.epochs} ({dt:.1f}s) | Loss={avg_loss:.4f} | "
                f"mDice={metrics['mDice']:.2f} mIoU={metrics['mIoU']:.2f} mAUPR={metrics['mAUPR']:.2f} | "
                f"MA Dice={metrics['Dice_MA']:.2f} AUPR={metrics['AUPR_MA']:.2f}"
            )
            if score > best_score:
                best_score = score
                torch.save(
                    {
                        "variant": args.variant,
                        "config": cfg,
                        "epoch": epoch,
                        "image_size": (args.height, args.width),
                        "metrics": metrics,
                        "state_dict": model.state_dict(),
                    },
                    out_dir / "best_model.pth",
                )
        else:
            print(f"Epoch {epoch:03d}/{args.epochs} ({dt:.1f}s) | Loss={avg_loss:.4f}")

    # Save history & summary
    with open(out_dir / "train_history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"[Done] Saved best checkpoint & logs to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", type=str, default="baseline", choices=list(VARIANT_CONFIGS.keys()))
    parser.add_argument("--data_dir", type=str, default="data/idrid")
    parser.add_argument("--output_dir", type=str, default="checkpoints")
    parser.add_argument("--height", type=int, default=640)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=6)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--eval_every", type=int, default=20)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_pretrained", action="store_true")
    parser.add_argument("--no_amp", action="store_true")
    args = parser.parse_args()
    train(args)
