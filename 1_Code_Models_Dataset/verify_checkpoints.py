"""Re-evaluate submitted checkpoints with the modular code on the clean IDRiD test set.

    python verify_checkpoints.py --data_dir data/idrid --variants baseline improved_full
Writes results/local_verification.json (CPU is fine, ~1-2 s per image).
"""
import argparse, json
from pathlib import Path
import torch
from evaluate import load_checkpoint
from src.data.idrid_dataset import download_and_extract_idrid, discover_idrid_samples, IDRiDSegmentationDataset
from src.eval.metrics import LesionSegmentationMeter


def main(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = download_and_extract_idrid(a.data_dir)
    samples = discover_idrid_samples(str(root), "test")
    out = {}
    for v in a.variants:
        model, cfg, size = load_checkpoint(f"checkpoints_fullres/{v}/best_model.pth", dev)
        ds = IDRiDSegmentationDataset(samples, image_size=size, is_train=False,
                                      use_clahe=cfg["use_clahe"], stress_scenario=a.scenario)
        meter = LesionSegmentationMeter()
        with torch.no_grad():
            for it in ds:
                meter.update(model(it["image"].unsqueeze(0).to(dev), return_aux=False), it["mask"].unsqueeze(0).to(dev))
        out[v] = meter.compute()
        print(v, a.scenario, {k: out[v][k] for k in ("mDice", "mIoU", "mAUPR")}, flush=True)
    Path("results").mkdir(exist_ok=True)
    json.dump({"scenario": a.scenario, "results": out}, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/idrid")
    ap.add_argument("--variants", nargs="+", default=["baseline", "improved_full"])
    ap.add_argument("--scenario", default="clean")
    ap.add_argument("--out", default="results/local_verification.json")
    main(ap.parse_args())
