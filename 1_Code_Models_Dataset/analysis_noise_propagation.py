"""
Root-cause probe: where does Gaussian sensor noise get amplified inside WFDENet?

For each model and each of the 5 pyramid levels we measure the *relative perturbation*
    r(z) = || z(noisy) - z(clean) ||_2 / || z(clean) ||_2
at four points of the network, averaged over test images:
    enc   : lateral encoder features (input to the DWT)
    hf_in : Haar high-frequency sub-bands (LH/HL/HH) entering CCFAM / AdaptiveCCFAM
    hf_out: the same sub-bands after CCFAM / AdaptiveCCFAM
    logits: final segmentation logits
gain = r(hf_out) / r(hf_in) > 1 means the frequency-attention module amplifies the noise
perturbation relative to the signal; < 1 means it suppresses it.

    python analysis_noise_propagation.py --n_images 6 --sigma 20
Writes results_robustness/noise_propagation.csv and charts/noise_propagation.png
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import robustness_eval as R  # noqa: E402
from src.data.preprocessing import apply_fundus_clahe, normalize_fundus  # noqa: E402
from src.data.stress_test import degrade_gaussian_noise  # noqa: E402


def rel(a, b):
    return float((a - b).norm() / (b.norm() + 1e-12))


@torch.inference_mode()
def probe(model, cfg, img_clean, img_noisy):
    caps = {}

    def hook(name):
        def f(mod, inp, out):
            caps.setdefault(name, []).append((inp[0].detach().float().clone(), out.detach().float().clone()))
        return f

    hs = [m.register_forward_hook(hook(f"ccfam{i}")) for i, m in enumerate(model.ccfams)]
    hs += [m.register_forward_hook(hook(f"lat{i}")) for i, m in enumerate(model.lateral_convs)]
    logits = []
    for im in (img_clean, img_noisy):
        x = apply_fundus_clahe(im) if cfg.get("use_clahe", False) else im
        logits.append(model(torch.from_numpy(normalize_fundus(x)).unsqueeze(0), return_aux=False))
    for h in hs:
        h.remove()
    row = {"logits": rel(logits[1], logits[0])}
    for i in range(5):
        (ci, co), (ni, no) = caps[f"ccfam{i}"]
        (_, lc), (_, ln) = caps[f"lat{i}"]
        row[f"enc_L{i}"] = rel(ln, lc)
        row[f"hf_in_L{i}"] = rel(ni, ci)
        row[f"hf_out_L{i}"] = rel(no, co)
        row[f"gain_L{i}"] = row[f"hf_out_L{i}"] / max(row[f"hf_in_L{i}"], 1e-12)
    return row


def main(a):
    import pandas as pd

    torch.set_num_threads(a.threads)
    items, proto = R.load_test_set(a.data_dir, a.fallback_dir)
    items = items[: a.n_images]
    rows = []
    for name in a.models:
        if not R.MODELS[name].exists():
            continue
        model, cfg, _ = R.load_model(R.MODELS[name])
        per = [probe(model, cfg, it["img"], degrade_gaussian_noise(it["img"], a.sigma, 42 + i)) for i, it in enumerate(items)]
        avg = {k: float(np.mean([p[k] for p in per])) for k in per[0]}
        rows.append({"Variant": name, **avg})
        print(name, {k: round(v, 3) for k, v in avg.items() if k.startswith("gain") or k == "logits"}, flush=True)
    df = pd.DataFrame(rows).round(4)
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "noise_propagation.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (out / "charts").mkdir(exist_ok=True)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4))
    lv = np.arange(5)
    for _, r in df.iterrows():
        axs[0].plot(lv, [r[f"gain_L{i}"] for i in lv], "o-", label=r.Variant)
        axs[1].plot(["enc (L0)", "HF in (L0)", "HF out (L0)", "logits"],
                    [r["enc_L0"], r["hf_in_L0"], r["hf_out_L0"], r["logits"]], "o-", label=r.Variant)
    axs[0].axhline(1.0, color="k", lw=0.8, ls="--")
    axs[0].set_xticks(lv)
    axs[0].set_xticklabels([f"L{i}\n(stride {2 ** (i + 1)})" for i in lv])
    axs[0].set_ylabel("perturbation gain through (Adaptive)CCFAM")
    axs[0].set_title(f"Noise amplification in the high-frequency branch (σ={a.sigma:g})")
    axs[1].set_ylabel("relative perturbation ‖noisy−clean‖/‖clean‖")
    axs[1].set_title("Perturbation along the finest level")
    for ax in axs:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out / "charts" / "noise_propagation.png", dpi=150)
    print(f"[saved] {out / 'noise_propagation.csv'} (protocol={proto}, n={len(items)})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=str(ROOT / "data/idrid"))
    ap.add_argument("--fallback_dir", default=str(ROOT / "stress_test_split"))
    ap.add_argument("--output_dir", default=str(ROOT / "results_robustness"))
    ap.add_argument("--models", nargs="+", default=["baseline", "baseline_robaug", "ablation_clahe", "improved_full",
                                                    "baseline_v2", "wfdenet_plus_v2"])
    ap.add_argument("--n_images", type=int, default=6)
    ap.add_argument("--sigma", type=float, default=20.0)
    ap.add_argument("--threads", type=int, default=2)
    main(ap.parse_args())
