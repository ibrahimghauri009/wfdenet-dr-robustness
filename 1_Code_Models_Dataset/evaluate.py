"""
Comparative Evaluation & Failure-Case Analysis Script (Baseline vs Improved WFDENet-Plus).

Evaluates checkpoints across:
  - clean (standard IDRiD test set, 27 images)
  - low_illumination
  - gaussian_noise
  - defocus_blur
  - low_resolution
  - combined_hard

Outputs:
  - results/comparison_metrics.json
  - results/comparison_table.csv
  - results/visuals/<scenario>/<image_id>_compare.png
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from train import build_model_and_loss, VARIANT_CONFIGS
from src.data.idrid_dataset import download_and_extract_idrid, discover_idrid_samples, IDRiDSegmentationDataset
from src.data.stress_test import STRESS_SCENARIOS
from src.eval.metrics import LesionSegmentationMeter, save_comparison_figure


def load_checkpoint(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model, _ = build_model_and_loss(cfg, pretrained_backbone=False)
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device).eval()
    return model, cfg, ckpt.get("image_size", (640, 960))


@torch.no_grad()
def run_evaluation(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seg_root = download_and_extract_idrid(args.data_dir)
    test_samples = discover_idrid_samples(str(seg_root), split="test")

    base_model, base_cfg, img_size = load_checkpoint(args.baseline_ckpt, device)
    imp_model, imp_cfg, _ = load_checkpoint(args.improved_ckpt, device)

    out_dir = Path(args.output_dir)
    vis_root = out_dir / "visuals"
    out_dir.mkdir(parents=True, exist_ok=True)

    scenarios = args.scenarios if args.scenarios else list(STRESS_SCENARIOS.keys())
    all_rows = []
    full_json = {}

    for scen in scenarios:
        base_ds = IDRiDSegmentationDataset(
            test_samples, image_size=img_size, is_train=False,
            use_clahe=base_cfg["use_clahe"], stress_scenario=scen,
        )
        imp_ds = IDRiDSegmentationDataset(
            test_samples, image_size=img_size, is_train=False,
            use_clahe=imp_cfg["use_clahe"], stress_scenario=scen,
        )

        base_meter = LesionSegmentationMeter()
        imp_meter = LesionSegmentationMeter()

        scen_vis_dir = vis_root / scen
        scen_vis_dir.mkdir(parents=True, exist_ok=True)

        for idx in range(len(test_samples)):
            b_item = base_ds[idx]
            i_item = imp_ds[idx]

            b_img = b_item["image"].unsqueeze(0).to(device)
            i_img = i_item["image"].unsqueeze(0).to(device)
            gt_mask = b_item["mask"].unsqueeze(0).to(device)

            b_logits = base_model(b_img, return_aux=False)
            i_logits = imp_model(i_img, return_aux=False)

            base_meter.update(b_logits, gt_mask)
            imp_meter.update(i_logits, gt_mask)

            if idx < args.num_visuals:
                save_comparison_figure(
                    raw_rgb=b_item["raw_rgb"],
                    gt_masks=b_item["mask"].numpy(),
                    base_probs=torch.sigmoid(b_logits)[0].cpu().numpy(),
                    imp_probs=torch.sigmoid(i_logits)[0].cpu().numpy(),
                    save_path=str(scen_vis_dir / f"{b_item['id']}_compare.png"),
                    title=f"{b_item['id']} — Scenario: {scen}",
                )

        base_res = base_meter.compute()
        imp_res = imp_meter.compute()

        full_json[scen] = {"baseline": base_res, "improved": imp_res}
        all_rows.append({"Scenario": scen, "Model": "Baseline WFDENet", **base_res})
        all_rows.append({"Scenario": scen, "Model": "Improved WFDENet-Plus", **imp_res})

        print(
            f"[{scen:16s}] Baseline: mDice={base_res['mDice']:5.2f} mIoU={base_res['mIoU']:5.2f} mAUPR={base_res['mAUPR']:5.2f} (MA Dice={base_res['Dice_MA']:5.2f}) | "
            f"Improved: mDice={imp_res['mDice']:5.2f} mIoU={imp_res['mIoU']:5.2f} mAUPR={imp_res['mAUPR']:5.2f} (MA Dice={imp_res['Dice_MA']:5.2f})"
        )

    df = pd.DataFrame(all_rows)
    df.to_csv(out_dir / "comparison_table.csv", index=False)
    with open(out_dir / "comparison_metrics.json", "w") as f:
        json.dump(full_json, f, indent=2)
    print(f"\n[Saved] Tables and visuals written to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/idrid")
    parser.add_argument("--baseline_ckpt", type=str, default="checkpoints_fullres/baseline/best_model.pth")
    parser.add_argument("--improved_ckpt", type=str, default="checkpoints_fullres/improved_full/best_model.pth")
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--num_visuals", type=int, default=5)
    parser.add_argument("--scenarios", nargs="*", default=None)
    args = parser.parse_args()
    run_evaluation(args)
