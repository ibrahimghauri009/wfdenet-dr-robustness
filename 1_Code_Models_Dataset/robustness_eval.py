"""
Robustness re-evaluation with per-image statistics, held-out corruptions and
paired bootstrap confidence intervals.

Why this script exists
----------------------
The stress tests in `colab/fullres_train_eval.py` and `V2_.../v2_option12_train_eval.py`
use the *same degradation functions* that the robust models were trained with
(RobAug samples gamma/vignette, Gaussian noise, Gaussian blur and down-sampling, and
the v2 ranges reach exactly the test parameters gamma=2.2 / sigma=20). A reviewer will
ask whether the gains survive corruptions the model never saw. This script adds:

  * SEEN      : the 6 original scenarios (identical maths and seeds 42+idx)
  * UNSEEN    : 6 held-out corruption families never used in any training run
                (JPEG, motion blur, cataract-like haze, side illumination,
                 colour cast, impulse noise)
  * EXTRAP    : seen families at severities beyond every training range
  * Per-image TP / predicted / GT pixel counts at the official 11 AUPR thresholds
    (same protocol as WFDENet's mmseg `AUPR` / `IoU_and_Dice` metrics), so results
    can be re-aggregated globally and *paired-bootstrapped over test images*.

Usage
-----
    # Original IDRiD (exact full-res protocol; recommended on Colab GPU, ~10 min):
    python robustness_eval.py --data_dir data/idrid
    # No raw IDRiD available: uses the bundled stress_test_split/clean (640x960 JPEG)
    # up-sampled to 960x1440 and scores against the 640x960 masks (relative comparisons
    # between models stay valid; absolute numbers are lower than the full-res protocol):
    python robustness_eval.py
    # Then aggregate tables + bootstrap CIs + figures:
    python robustness_eval.py --aggregate_only

Outputs (default results_robustness/): per_image/*.npz, summary_table.csv,
paired_bootstrap.csv, group_summary.csv, charts/*.png, protocol.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.preprocessing import apply_fundus_clahe, normalize_fundus  # noqa: E402
from src.data.stress_test import (  # noqa: E402
    degrade_combined_hard,
    degrade_defocus_blur,
    degrade_gaussian_noise,
    degrade_low_illumination,
    degrade_low_resolution,
)

CLASSES = ["EX", "HE", "SE", "MA"]
FULL_SIZE = (960, 1440)  # (H, W) — official WFDENet IDRiD inference size
THRESHS = np.linspace(0.0, 1.0, 11)  # official WFDENet AUPR thresholds
V2 = ROOT.parent / "V2_Option1_Option2_Upgraded" / "checkpoints_v2"
MODELS = {
    "baseline": ROOT / "checkpoints_fullres/baseline/best_model.pth",
    "baseline_robaug": ROOT / "checkpoints_fullres/baseline_robaug/best_model.pth",
    "improved_full": ROOT / "checkpoints_fullres/improved_full/best_model.pth",
    "baseline_v2": V2 / "baseline_v2/best_model.pth",
    "wfdenet_plus_v2": V2 / "wfdenet_plus_v2/best_model.pth",
    "ablation_clahe": ROOT / "checkpoints_fullres/ablation_clahe/best_model.pth",
    # v3 (produced by V2_Option1_Option2_Upgraded/v3_matched_control_colab.py; skipped until they exist).
    # Copy its checkpoints_v3/ folder next to checkpoints_v2/ before running this script.
    "baseline_matched_v3": V2.parent / "checkpoints_v3/baseline_matched_v3_seed42/best_val_model.pth",
    "wfdenet_plus_v3": V2.parent / "checkpoints_v3/wfdenet_plus_v3_seed42/best_val_model.pth",
}


# --------------------------------------------------------------------------------------
# Held-out corruptions (never used by RobAug in v1 or v2)
# --------------------------------------------------------------------------------------
def _fov(img):
    return (cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) > 10)[..., None]


def c_jpeg(img, quality=10):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def c_motion_blur(img, length=15, angle=45.0):
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle, 1.0)
    k = cv2.warpAffine(k, rot, (length, length))
    return cv2.filter2D(img, -1, k / k.sum())


def c_haze(img, veil=0.45, sigma=40.0, lift=18.0):
    """Cataract-like scattering veil: low-frequency glare added, local contrast reduced."""
    x = img.astype(np.float32)
    v = cv2.GaussianBlur(x, (0, 0), sigma)
    out = (1 - veil) * x + veil * v + lift
    return np.where(_fov(img), np.clip(out, 0, 255), x).astype(np.uint8)


def c_side_illumination(img, lo=0.35, hi=1.1, gamma=1.2):
    """Off-axis illumination: horizontal brightness ramp (training only saw centred vignettes)."""
    x = np.power(img.astype(np.float32) / 255.0, gamma)
    ramp = np.linspace(lo, hi, img.shape[1], dtype=np.float32)[None, :, None]
    return np.clip(x * ramp * 255.0, 0, 255).astype(np.uint8)


def c_color_cast(img, gains=(0.80, 1.10, 1.30)):
    """White-balance shift between camera vendors (cool cast)."""
    return np.clip(img.astype(np.float32) * np.array(gains, np.float32)[None, None, :], 0, 255).astype(np.uint8)


def c_impulse(img, amount=0.02, seed=0):
    rng = np.random.default_rng(seed)
    out = img.copy()
    r = rng.random(img.shape[:2])
    out[r < amount / 2] = 0
    out[r > 1 - amount / 2] = 255
    return out


SCENARIOS = {
    # --- seen families (identical to the Colab stress tests) ---
    "clean": ("seen", lambda im, s: im),
    "low_illumination": ("seen", lambda im, s: degrade_low_illumination(im, 2.2, 0.55)),
    "gaussian_noise": ("seen", lambda im, s: degrade_gaussian_noise(im, 20.0, s)),
    "defocus_blur": ("seen", lambda im, s: degrade_defocus_blur(im, 9, 2.5)),
    "low_resolution": ("seen", lambda im, s: degrade_low_resolution(im, 0.25)),
    "combined_hard": ("seen", lambda im, s: degrade_combined_hard(im, s)),
    # --- held-out corruption families ---
    "jpeg_q10": ("unseen", lambda im, s: c_jpeg(im, 10)),
    "motion_blur": ("unseen", lambda im, s: c_motion_blur(im, 15, 45.0)),
    "haze": ("unseen", lambda im, s: c_haze(im)),
    "side_illumination": ("unseen", lambda im, s: c_side_illumination(im)),
    "color_cast": ("unseen", lambda im, s: c_color_cast(im)),
    "impulse_noise": ("unseen", lambda im, s: c_impulse(im, 0.02, s)),
    # --- seen families beyond every training range ---
    "gaussian_noise_s35": ("extrap", lambda im, s: degrade_gaussian_noise(im, 35.0, s)),
    "low_illumination_g3": ("extrap", lambda im, s: degrade_low_illumination(im, 3.0, 0.6)),
    "defocus_blur_s4": ("extrap", lambda im, s: degrade_defocus_blur(im, 15, 4.0)),
}


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
def load_test_set(data_dir, fallback_dir):
    """Returns (items, protocol). items: list of dict(id, img[960x1440x3], mask[4,h,w])."""
    root = Path(data_dir)
    if root.exists() and list(root.rglob("1. Original Images")):
        from src.data.idrid_dataset import discover_idrid_samples

        seg_root = list(root.rglob("1. Original Images"))[0].parent
        items = []
        for s in discover_idrid_samples(str(seg_root), "test"):
            im = cv2.cvtColor(cv2.imread(str(s["image"])), cv2.COLOR_BGR2RGB)
            im = cv2.resize(im, (FULL_SIZE[1], FULL_SIZE[0]), interpolation=cv2.INTER_LINEAR)
            ms = np.zeros((4, *FULL_SIZE), np.uint8)
            for ci, c in enumerate(CLASSES):
                mp = s["masks"].get(c)
                if mp is not None:
                    m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                    if m is None:
                        from PIL import Image
                        m = np.array(Image.open(mp).convert("L"))
                    ms[ci] = cv2.resize(m, (FULL_SIZE[1], FULL_SIZE[0]), interpolation=cv2.INTER_NEAREST) > 0
            items.append({"id": s["id"], "img": im, "mask": ms})
        return items, "original_idrid_960x1440"

    fb = Path(fallback_dir)
    items = []
    for p in sorted((fb / "clean").glob("*.jpg")):
        im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        h, w = im.shape[:2]
        ms = np.zeros((4, h, w), np.uint8)
        for ci, c in enumerate(CLASSES):
            mp = fb / "masks" / f"{p.stem}_{c}.png"
            if mp.exists():
                ms[ci] = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) > 0
        im = cv2.resize(im, (FULL_SIZE[1], FULL_SIZE[0]), interpolation=cv2.INTER_LINEAR)
        items.append({"id": p.stem, "img": im, "mask": ms})
    if not items:
        raise FileNotFoundError(f"No IDRiD under {data_dir} and no fallback images under {fb}/clean")
    return items, f"fallback_stress_split_{h}x{w}_upsampled_to_960x1440"


def load_model(path):
    from train import build_model_and_loss

    ck = torch.load(path, map_location="cpu", weights_only=False)
    m, _ = build_model_and_loss(ck["config"], pretrained_backbone=False)
    m.load_state_dict(ck["state_dict"], strict=True)
    return m.eval(), ck["config"], int(ck.get("epoch", -1))


# --------------------------------------------------------------------------------------
# Per-image statistics (official global-pixel protocol, kept per image for bootstrap)
# --------------------------------------------------------------------------------------
@torch.no_grad()
def image_stats(probs, gt):
    """probs: float32 [4,h,w] in [0,1]; gt: bool [4,h,w]. Returns tp[11,4], p[11,4], g[4]."""
    pr = torch.from_numpy(probs)
    g = torch.from_numpy(gt)
    tp = np.zeros((len(THRESHS), 4))
    pp = np.zeros((len(THRESHS), 4))
    for ti, th in enumerate(THRESHS):
        pb = pr > float(th)
        tp[ti] = (pb & g).flatten(1).sum(1).numpy()
        pp[ti] = pb.flatten(1).sum(1).numpy()
    return tp, pp, g.flatten(1).sum(1).numpy().astype(np.float64)


@torch.inference_mode()
def run_inference(args):
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    items, protocol = load_test_set(args.data_dir, args.fallback_dir)
    out = Path(args.output_dir)
    (out / "per_image").mkdir(parents=True, exist_ok=True)
    json.dump({"protocol": protocol, "n_images": len(items), "ids": [it["id"] for it in items],
               "thresholds": THRESHS.tolist(), "scenarios": {k: v[0] for k, v in SCENARIOS.items()}},
              open(out / "protocol.json", "w"), indent=2)
    print(f"[data] {len(items)} test images | protocol={protocol}", flush=True)

    models = [m for m in args.models if MODELS[m].exists()]
    scen_order = [s for s in args.scenarios if s in SCENARIOS]
    loaded = {}
    for scen in scen_order:
        degraded = None
        for name in models:
            f = out / "per_image" / f"{name}__{scen}.npz"
            if f.exists():
                continue
            if degraded is None:
                degraded = [SCENARIOS[scen][1](it["img"], 42 + i) for i, it in enumerate(items)]
            if name not in loaded:
                m_, c_, e_ = load_model(MODELS[name])
                loaded[name] = (m_.to(device), c_, e_)
            model, cfg, _ = loaded[name]
            t0 = time.time()
            TP, PP, G = [], [], []
            for img, it in zip(degraded, items):
                x = apply_fundus_clahe(img) if cfg.get("use_clahe", False) else img
                x = torch.from_numpy(normalize_fundus(x)).unsqueeze(0).to(device)
                probs = torch.sigmoid(model(x, return_aux=False))[0].float().cpu().numpy()
                h, w = it["mask"].shape[1:]
                if (h, w) != FULL_SIZE:  # fallback: score on the native mask grid
                    probs = np.stack([cv2.resize(p, (w, h), interpolation=cv2.INTER_AREA) for p in probs])
                tp, pp, g = image_stats(probs.astype(np.float32), it["mask"].astype(bool))
                TP.append(tp); PP.append(pp); G.append(g)
            np.savez_compressed(f, tp=np.array(TP), pp=np.array(PP), g=np.array(G))
            print(f"[{scen:20s}] {name:16s} done in {time.time() - t0:5.0f}s", flush=True)


# --------------------------------------------------------------------------------------
# Aggregation, bootstrap and charts
# --------------------------------------------------------------------------------------
def global_metrics(tp, pp, g):
    """tp/pp: [N,11,4], g: [N,4] summed over the chosen images -> dict of metrics (%)."""
    TP, PP, G = tp.sum(0), pp.sum(0), g.sum(0)
    i5 = 5  # threshold 0.5
    inter, pa = TP[i5], PP[i5]
    with np.errstate(divide="ignore", invalid="ignore"):
        dice = np.where(pa + G > 0, 2 * inter / (pa + G), 0.0) * 100
        iou = np.where(pa + G - inter > 0, inter / (pa + G - inter), 0.0) * 100
        ppv = np.nan_to_num(TP / PP, nan=1.0)
        rec = np.nan_to_num(TP / G[None, :], nan=0.0)
    aupr = np.array([np.trapezoid(ppv[np.argsort(rec[:, c]), c], np.sort(rec[:, c])) for c in range(4)]) * 100
    return dice, iou, aupr


def load_npz(out, name, scen):
    f = out / "per_image" / f"{name}__{scen}.npz"
    if not f.exists():
        return None
    d = np.load(f)
    return d["tp"], d["pp"], d["g"]


def aggregate(args):
    import pandas as pd

    out = Path(args.output_dir)
    proto = json.load(open(out / "protocol.json"))
    rows = []
    for name in MODELS:
        for scen, (grp, _) in SCENARIOS.items():
            r = load_npz(out, name, scen)
            if r is None:
                continue
            dice, iou, aupr = global_metrics(*r)
            row = {"Variant": name, "Scenario": scen, "Group": grp,
                   "mDice": dice.mean(), "mIoU": iou.mean(), "mAUPR": aupr.mean()}
            for ci, c in enumerate(CLASSES):
                row[f"Dice_{c}"], row[f"AUPR_{c}"] = dice[ci], aupr[ci]
            rows.append(row)
    df = pd.DataFrame(rows).round(2)
    df.to_csv(out / "summary_table.csv", index=False)

    # Mean over corruption groups (only for variants that have every scenario of the group)
    grp_rows = []
    for name in df.Variant.unique():
        d = df[df.Variant == name]
        r = {"Variant": name}
        for grp in ["seen", "unseen", "extrap"]:
            need = [s for s, (gg, _) in SCENARIOS.items() if gg == grp and s != "clean"]
            have = d[d.Scenario.isin(need)]
            r[f"{grp}_mean_mDice"] = round(have.mDice.mean(), 2) if len(have) == len(need) else np.nan
        cl = d[d.Scenario == "clean"]
        r["clean_mDice"] = float(cl.mDice.iloc[0]) if len(cl) else np.nan
        grp_rows.append(r)
    gdf = pd.DataFrame(grp_rows)
    gdf.to_csv(out / "group_summary.csv", index=False)

    # Paired bootstrap over test images
    pairs = [
        ("improved_full", "baseline", "v1 claim: Plus vs. plain baseline"),
        ("improved_full", "baseline_robaug", "v1 fair control: Plus vs. baseline+RobAug"),
        ("baseline_robaug", "baseline", "v1: effect of RobAug alone"),
        ("wfdenet_plus_v2", "baseline_v2", "v2 claim: Plus vs. plain baseline (confounded)"),
        ("wfdenet_plus_v2", "baseline_robaug", "v2 Plus vs. v1 baseline+RobAug (budget differs)"),
        ("wfdenet_plus_v3", "baseline_matched_v3", "v3 fully matched: architecture only, val-selected"),
        ("ablation_clahe", "baseline_robaug", "v1: effect of CLAHE (given RobAug)"),
        ("improved_full", "ablation_clahe", "v1: architecture+loss (given RobAug+CLAHE)"),
    ]
    rng = np.random.default_rng(0)
    B = args.n_boot
    brows = []
    for a, b, label in pairs:
        for scen, (grp, _) in SCENARIOS.items():
            ra, rb = load_npz(out, a, scen), load_npz(out, b, scen)
            if ra is None or rb is None:
                continue
            n = ra[0].shape[0]
            da, _, pa_ = global_metrics(*ra)
            db, _, pb_ = global_metrics(*rb)
            diffs, diffs_ap = np.empty(B), np.empty(B)
            for k in range(B):
                idx = rng.integers(0, n, n)
                xa = global_metrics(ra[0][idx], ra[1][idx], ra[2][idx])
                xb = global_metrics(rb[0][idx], rb[1][idx], rb[2][idx])
                diffs[k] = xa[0].mean() - xb[0].mean()
                diffs_ap[k] = xa[2].mean() - xb[2].mean()
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
            alo, ahi = np.percentile(diffs_ap, [2.5, 97.5])
            brows.append({"Comparison": label, "A": a, "B": b, "Scenario": scen, "Group": grp,
                          "dDice": round(da.mean() - db.mean(), 2), "dDice_CI95_lo": round(lo, 2),
                          "dDice_CI95_hi": round(hi, 2), "p_boot": round(min(p, 1.0), 4),
                          "dAUPR": round(pa_.mean() - pb_.mean(), 2), "dAUPR_CI95_lo": round(alo, 2),
                          "dAUPR_CI95_hi": round(ahi, 2),
                          "significant_95": bool(lo > 0 or hi < 0)})
    bdf = pd.DataFrame(brows)
    bdf.to_csv(out / "paired_bootstrap.csv", index=False)

    make_charts(df, bdf, out, proto)
    print(f"[aggregate] protocol={proto['protocol']}  ->  {out}")
    show = df.pivot(index="Scenario", columns="Variant", values="mDice")
    print(show.reindex([s for s in SCENARIOS if s in show.index]).to_string())
    print(gdf.to_string(index=False))
    if len(bdf):
        print(bdf[["Comparison", "Scenario", "dDice", "dDice_CI95_lo", "dDice_CI95_hi", "significant_95"]].to_string(index=False))


def make_charts(df, bdf, out, proto):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (out / "charts").mkdir(exist_ok=True)
    order = [s for s in SCENARIOS if s in set(df.Scenario)]
    variants = [v for v in ["baseline", "baseline_robaug", "improved_full", "baseline_v2", "wfdenet_plus_v2",
                            "baseline_matched_v3", "wfdenet_plus_v3"] if v in set(df.Variant)]
    colors = {"baseline": "#8c8c8c", "baseline_robaug": "#4e79a7", "improved_full": "#f28e2b",
              "baseline_v2": "#bab0ac", "wfdenet_plus_v2": "#e15759",
              "baseline_matched_v3": "#59a14f", "wfdenet_plus_v3": "#b07aa1"}
    fig, ax = plt.subplots(figsize=(16, 5.2))
    w = 0.8 / max(1, len(variants))
    x = np.arange(len(order))
    for i, v in enumerate(variants):
        d = df[df.Variant == v].set_index("Scenario").reindex(order)
        ax.bar(x + i * w - 0.4 + w / 2, d.mDice.values, w, label=v, color=colors[v])
    for k, s in enumerate(order):
        grp = SCENARIOS[s][0]
        if grp != "seen":
            ax.axvspan(k - 0.5, k + 0.5, color="#f3f3f3" if grp == "unseen" else "#fbeee0", zorder=-1)
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=30, ha="right")
    ax.set_ylabel("mDice (%)")
    ax.set_title(f"mDice under seen / held-out (grey) / beyond-range (orange) corruptions — {proto['protocol']}")
    ax.legend(ncol=5, fontsize=9, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out / "charts" / "robustness_all_scenarios.png", dpi=150)
    plt.close(fig)

    if len(bdf):
        sub = bdf[bdf.Comparison.str.startswith("v1 fair control")]
        if len(sub):
            sub = sub.set_index("Scenario").reindex([s for s in order if s in set(sub.Scenario)])
            fig, ax = plt.subplots(figsize=(10, 5))
            y = np.arange(len(sub))
            err = np.vstack([sub.dDice - sub.dDice_CI95_lo, sub.dDice_CI95_hi - sub.dDice])
            ax.errorbar(sub.dDice, y, xerr=err, fmt="o", color="#e15759", capsize=3)
            ax.axvline(0, color="k", lw=0.8)
            ax.set_yticks(y)
            ax.set_yticklabels(sub.index)
            ax.invert_yaxis()
            ax.set_xlabel("Δ mDice (WFDENet-Plus − Baseline+RobAug), 95% paired bootstrap CI")
            ax.set_title("Does the architecture help beyond augmentation? (v1 controlled pair)")
            ax.grid(axis="x", alpha=0.3)
            plt.tight_layout()
            plt.savefig(out / "charts" / "fair_control_bootstrap_ci.png", dpi=150)
            plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=str(ROOT / "data/idrid"))
    ap.add_argument("--fallback_dir", default=str(ROOT / "stress_test_split"))
    ap.add_argument("--output_dir", default=str(ROOT / "results_robustness"))
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--scenarios", nargs="+", default=list(SCENARIOS))
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--aggregate_only", action="store_true")
    a = ap.parse_args()
    if not a.aggregate_only:
        run_inference(a)
    aggregate(a)
