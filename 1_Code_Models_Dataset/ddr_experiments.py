"""
DDR experiments: (1) cross-dataset test of IDRiD-trained models on DDR, (2) training on DDR.

Protocol (follows the official WFDENet DDR config where it applies):
  * DDR official split 383 train / 149 valid / 225 test, images resized to 1024x1024, Dice/IoU @0.5,
    AUPR over 11 thresholds, one binary mask per lesion class.
  * Checkpoints are selected on the official DDR *validation* split only.
  * Both DDR-trained variants use the same recipe (RobAug, EMA, balanced loss); only the architecture differs.
  * Normalisation in cross-dataset tests: the statistics of the dataset the model was TRAINED on are the primary
    result ("source"); the target dataset's statistics are reported as a secondary result ("target").

    python ddr_experiments.py cross --ddr <root> --out <dir> [--models a b ...]
    python ddr_experiments.py train --ddr <root> --out <dir> --variant baseline_ddr
    python ddr_experiments.py test  --ddr <root> --out <dir> --idrid <root> --variant baseline_ddr
    python ddr_experiments.py summarize --out <dir>
"""

import argparse
import copy
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import robustness_eval as R  # noqa: E402
from src.data.preprocessing import WFDENET_MEAN, WFDENET_STD, apply_fundus_clahe  # noqa: E402
from src.data.stress_test import (degrade_defocus_blur, degrade_gaussian_noise,  # noqa: E402
                                  degrade_low_illumination, degrade_low_resolution)
from train import build_model_and_loss  # noqa: E402

CLASSES = ["EX", "HE", "SE", "MA"]
STATS = {
    "idrid": (WFDENET_MEAN, WFDENET_STD),
    "ddr": (np.array([81.205, 50.636, 21.216], np.float32), np.array([76.252, 48.798, 21.625], np.float32)),
}
SIZE = int(os.environ.get("DDR_SIZE", 1024))
CROP = int(os.environ.get("DDR_CROP", 768))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42

RECIPE = dict(use_clahe=False, use_ftb_loss=True, robust_aug=True, use_ema=True)
VARIANTS = {
    "baseline_ddr": dict(model_type="baseline", use_adaptive_ccfam=False, use_multiscale_lfb=False, **RECIPE),
    "wfdenet_plus_ddr": dict(model_type="improved", use_adaptive_ccfam=True, use_multiscale_lfb=True, **RECIPE),
}


# ------------------------------------------------------------------ data
def load_ddr(root, split):
    base = [p for p in Path(root).rglob("image") if p.is_dir() and p.parent.name == split]
    assert len(base) == 1, f"expected one {split}/image under {root}, found {base}"
    base = base[0].parent
    files = sorted((base / "image").glob("*.jpg"))

    def one(p):
        im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        im = cv2.resize(im, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
        ms = np.zeros((4, SIZE, SIZE), np.uint8)
        for c, cls in enumerate(CLASSES):
            m = cv2.imread(str(base / "label" / cls / f"{p.stem}.tif"), cv2.IMREAD_GRAYSCALE)
            assert m is not None, f"missing {cls} mask for {p.stem}"
            ms[c] = cv2.resize(m, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST) > 0
        return {"id": p.stem, "img": im, "mask": ms}

    with ThreadPoolExecutor(4) as ex:
        items = list(ex.map(one, files))
    print(f"[ddr] {split}: {len(items)} images, with lesions: "
          f"{ {c: int(sum(it['mask'][i].any() for it in items)) for i, c in enumerate(CLASSES)} }", flush=True)
    return items


def norm(img, stats):
    mean, std = STATS[stats]
    return torch.from_numpy(np.transpose((img.astype(np.float32) - mean) / std, (2, 0, 1)).astype(np.float32))


class DDRCrops(Dataset):
    """Same crop / geometric / photometric / RobAug pipeline as the v3 IDRiD runs."""

    def __init__(self, items, crops=3):
        self.items, self.crops = items, crops
        self.pos = [np.argwhere(it["mask"].max(0) > 0).astype(np.int16) for it in items]

    def __len__(self):
        return len(self.items) * self.crops

    def __getitem__(self, idx):
        k = idx % len(self.items)
        it, pos = self.items[k], self.pos[k]
        lim = SIZE - CROP
        if len(pos) and np.random.rand() < 0.70:
            cy, cx = (int(v) for v in pos[np.random.randint(len(pos))])
            y0 = int(np.clip(cy - CROP // 2 + np.random.randint(-96, 97), 0, lim))
            x0 = int(np.clip(cx - CROP // 2 + np.random.randint(-96, 97), 0, lim))
        else:
            y0, x0 = np.random.randint(0, lim + 1), np.random.randint(0, lim + 1)
        img = it["img"][y0:y0 + CROP, x0:x0 + CROP].copy()
        ms = it["mask"][:, y0:y0 + CROP, x0:x0 + CROP].astype(np.float32).copy()
        if np.random.rand() < 0.5:
            img, ms = img[:, ::-1], ms[:, :, ::-1]
        if np.random.rand() < 0.5:
            img, ms = img[::-1], ms[:, ::-1]
        r = np.random.randint(4)
        img, ms = np.ascontiguousarray(np.rot90(img, r)), np.ascontiguousarray(np.rot90(ms, r, axes=(1, 2)))
        if np.random.rand() < 0.5:
            M = cv2.getRotationMatrix2D((CROP / 2, CROP / 2), np.random.uniform(-25, 25), np.random.uniform(0.85, 1.15))
            img = cv2.warpAffine(img, M, (CROP, CROP), flags=cv2.INTER_LINEAR, borderValue=0)
            ms = np.stack([cv2.warpAffine(m, M, (CROP, CROP), flags=cv2.INTER_NEAREST, borderValue=0) for m in ms])
        if np.random.rand() < 0.5:
            img = np.clip(img.astype(np.float32) * np.random.uniform(0.88, 1.12) + np.random.uniform(-10, 10), 0, 255).astype(np.uint8)
        if np.random.rand() < 0.35:
            ch = np.random.randint(4)
            if ch == 0:
                img = degrade_low_illumination(img, np.random.uniform(1.3, 2.2), np.random.uniform(0.15, 0.50))
            elif ch == 1:
                img = degrade_gaussian_noise(img, np.random.uniform(6, 20), int(np.random.randint(1_000_000)))
            elif ch == 2:
                img = degrade_defocus_blur(img, int(np.random.choice([3, 5, 7])), np.random.uniform(0.8, 2.2))
            else:
                img = degrade_low_resolution(img, np.random.uniform(0.28, 0.6))
        return norm(img, "ddr"), torch.from_numpy(ms)


def seed_worker(_):
    s = torch.initial_seed() % 2 ** 32  # distinct augmentation stream per worker and epoch
    np.random.seed(s)
    random.seed(s)


# ------------------------------------------------------------------ evaluation
@torch.inference_mode()
def collect(model, cfg, items, stats):
    """Per-image TP / predicted / GT counts at the 11 official thresholds."""
    model.eval()
    TP, PP, G = [], [], []
    for it in items:
        img = apply_fundus_clahe(it["img"]) if cfg.get("use_clahe", False) else it["img"]
        with torch.amp.autocast("cuda", enabled=DEVICE.type == "cuda"):
            lg = model(norm(img, stats).unsqueeze(0).to(DEVICE), return_aux=False)
        pr = torch.sigmoid(lg.float())[0]
        g = torch.from_numpy(it["mask"]).to(DEVICE) > 0
        tp, pp = np.zeros((11, 4)), np.zeros((11, 4))
        for ti, th in enumerate(R.THRESHS):
            pb = pr > float(th)
            tp[ti] = (pb & g).flatten(1).sum(1).cpu().numpy()
            pp[ti] = pb.flatten(1).sum(1).cpu().numpy()
        TP.append(tp); PP.append(pp); G.append(g.flatten(1).sum(1).cpu().numpy().astype(np.float64))
    return np.array(TP), np.array(PP), np.array(G)


def report(tag, st, out):
    (out / "per_image").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "per_image" / f"{tag}.npz", tp=st[0], pp=st[1], g=st[2])
    d, i, a = R.global_metrics(*st)
    print(f"{tag:58s} mDice={d.mean():5.2f} mIoU={i.mean():5.2f} mAUPR={a.mean():5.2f} | Dice " +
          " ".join(f"{c}={v:.1f}" for c, v in zip(CLASSES, d)), flush=True)
    return d, i, a


def cross(a):
    items = load_ddr(a.ddr, "test")
    for name in a.models or list(R.MODELS):
        if not R.MODELS[name].exists():
            print(f"[missing] {name}", flush=True)
            continue
        todo = [(k, s) for k, s in [("source", "idrid"), ("target", "ddr")]
                if k in a.norms and not (Path(a.out) / "per_image" / f"{name}__idrid2ddr__{k}.npz").exists()]
        if not todo:
            continue
        m, cfg, _ = R.load_model(R.MODELS[name])
        m = m.to(DEVICE)
        for kind, stats in todo:
            report(f"{name}__idrid2ddr__{kind}", collect(m, cfg, items, stats), Path(a.out))


# ------------------------------------------------------------------ training
class BalancedFTBLoss(nn.Module):
    """Identical to the v2/v3 loss."""

    def __init__(self, alpha=0.40, beta=0.60, gamma=1.20, cw=(1.0, 1.15, 1.15, 1.50), bw=0.15, aw=0.40, eps=1e-5):
        super().__init__()
        self.alpha, self.beta, self.gamma, self.bw, self.aw, self.eps = alpha, beta, gamma, bw, aw, eps
        w = torch.tensor(cw)
        self.register_buffer("cw", w / w.mean())
        self.register_buffer("sx", torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3))
        self.register_buffer("sy", torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]]).view(1, 1, 3, 3))

    def _s(self, lg, t, use_b=True):
        p_, t_ = torch.sigmoid(lg).flatten(2), t.flatten(2)
        tp, fp, fn = (p_ * t_).sum(2), (p_ * (1 - t_)).sum(2), ((1 - p_) * t_).sum(2)
        dice = (2 * tp + self.eps) / ((p_ * p_).sum(2) + (t_ * t_).sum(2) + self.eps)
        tv = (tp + self.eps) / (tp + self.alpha * fp + self.beta * fn + self.eps)
        loss = (self.cw * (0.65 * (1 - dice).mean(0) + 0.35 * torch.pow(1 - tv, self.gamma).mean(0))).mean()
        if use_b:
            with torch.no_grad():
                b, c, h, w = t.shape
                tr = t.reshape(b * c, 1, h, w)
                e = torch.sqrt(F.conv2d(tr, self.sx, padding=1) ** 2 + F.conv2d(tr, self.sy, padding=1) ** 2 + 1e-8) > 0.1
                pw = 1.0 + 3.0 * e.float().reshape(b, c, h, w) + 1.5 * t
            loss = loss + self.bw * F.binary_cross_entropy_with_logits(lg, t, weight=pw)
        return loss

    def forward(self, o, t):
        return self._s(o["main"], t) + self.aw * (self._s(o["hfb"], t) + self._s(o["lfb"], t, False))


class EMA:
    def __init__(self, m, decay=0.995):
        self.m, self.d = copy.deepcopy(m).eval().requires_grad_(False), decay

    @torch.no_grad()
    def update(self, src):
        s = src.state_dict()
        for k, v in self.m.state_dict().items():
            v.mul_(self.d).add_(s[k].detach(), alpha=1 - self.d) if v.dtype.is_floating_point else v.copy_(s[k])


def train(a):
    cfg, out = VARIANTS[a.variant], Path(a.out)
    ck = out / "checkpoints_ddr" / a.variant
    ck.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
    tr, va = load_ddr(a.ddr, "train"), load_ddr(a.ddr, "valid")
    ds = DDRCrops(tr)
    loader = DataLoader(ds, batch_size=4, shuffle=True, drop_last=True, num_workers=a.workers, pin_memory=DEVICE.type == "cuda",
                        persistent_workers=a.workers > 0, worker_init_fn=seed_worker)
    epochs = max(1, round(a.steps / len(loader)))
    total = epochs * len(loader)
    model = build_model_and_loss(cfg, pretrained_backbone=os.environ.get("DDR_PRETRAINED", "1") == "1")[0].to(DEVICE)
    crit, ema = BalancedFTBLoss().to(DEVICE), EMA(model)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    warm = max(1, int(0.067 * total))  # same warm-up fraction as v3 (10 of 150 epochs), then cosine to 1 %
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.01 + 0.99 * 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    print(f"[{a.variant}] {epochs} epochs x {len(loader)} steps = {total} steps on {DEVICE}", flush=True)
    best, hist, t0 = -1.0, [], time.time()

    def save(name, ep, met):
        torch.save({"variant": a.variant, "config": cfg, "epoch": ep, "image_size": (SIZE, SIZE), "metrics": met,
                    "norm": "ddr", "selection": name, "state_dict": ema.m.state_dict()}, ck / f"{name}.pth")

    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for x, y in loader:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=DEVICE.type == "cuda"):
                loss = crit(model(x, return_aux=True), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step(); ema.update(model)
            tot += loss.item()
        late = (time.time() - t0) / 60 > a.max_minutes
        if ep % 4 == 0 or ep == epochs or late:
            d, i, ap = R.global_metrics(*collect(ema.m, cfg, va, "ddr"))  # validation split only
            met = {"mDice": float(d.mean()), "mIoU": float(i.mean()), "mAUPR": float(ap.mean())}
            hist.append({"epoch": ep, "loss": tot / len(loader), **met})
            print(f"[{a.variant}] ep {ep:02d}/{epochs} loss={tot / len(loader):.4f} VAL mDice={met['mDice']:.2f} "
                  f"mAUPR={met['mAUPR']:.2f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
            json.dump(hist, open(ck / "train_history.json", "w"), indent=2)
            sc = 0.5 * met["mDice"] + 0.5 * met["mAUPR"]
            if sc > best:
                best = sc
                save("best_val_model", ep, met)
            save("last_model", ep, met)
        if late:
            print(f"[{a.variant}] time limit reached at epoch {ep}: the schedule was NOT completed", flush=True)
            break


def test(a):
    """DDR-trained models on DDR test (225) and on IDRiD test (27, 960x1440)."""
    out = Path(a.out)
    ddr = load_ddr(a.ddr, "test")
    idrid = None
    if a.idrid:
        idrid, proto = R.load_test_set(a.idrid, "/nonexistent")
        print(f"[idrid] {len(idrid)} images, {proto}", flush=True)
    for sel in ["best_val_model", "last_model"]:
        if not (out / "checkpoints_ddr" / a.variant / f"{sel}.pth").exists():  # the submission includes only best_val_model
            continue
        m, cfg, ep = R.load_model(out / "checkpoints_ddr" / a.variant / f"{sel}.pth")
        m = m.to(DEVICE)
        print(f"-- {a.variant} {sel} (epoch {ep})", flush=True)
        report(f"{a.variant}__ddr2ddr__{sel}", collect(m, cfg, ddr, "ddr"), out)
        if idrid:
            for kind, stats in [("source", "ddr"), ("target", "idrid")]:
                report(f"{a.variant}__ddr2idrid__{kind}__{sel}", collect(m, cfg, idrid, stats), out)


def summarize(a):
    import pandas as pd
    rows = []
    for f in sorted((Path(a.out) / "per_image").glob("*.npz")):
        z = np.load(f)
        d, i, ap = R.global_metrics(z["tp"], z["pp"], z["g"])
        rows.append({"Run": f.stem, "n": len(z["g"]), "mDice": d.mean(), "mIoU": i.mean(), "mAUPR": ap.mean(),
                     **{f"Dice_{c}": v for c, v in zip(CLASSES, d)}, **{f"AUPR_{c}": v for c, v in zip(CLASSES, ap)}})
    df = pd.DataFrame(rows).round(2)
    df.to_csv(Path(a.out) / "ddr_summary.csv", index=False)
    print(df.iloc[:, :5].to_string(index=False))
    compare(Path(a.out))


def compare(out, n_boot=2000):
    """DDR-trained WFDENet-Plus minus the original network: mDice difference with a 95 % range (paired resampling of images)."""
    import pandas as pd
    rows = []
    for t in ["ddr2ddr", "ddr2idrid__source"]:
        fs = [out / "per_image" / f"{v}__{t}__best_val_model.npz" for v in VARIANTS]
        if not all(f.exists() for f in fs):
            continue
        base, plus = [[np.load(f)[k] for k in ("tp", "pp", "g")] for f in fs]
        dice = lambda m, i: R.global_metrics(*[x[i] for x in m])[0].mean()
        rng, n = np.random.default_rng(SEED), len(base[2])
        d = [dice(plus, i) - dice(base, i) for i in rng.integers(0, n, (n_boot, n))]
        lo, hi = np.percentile(d, [2.5, 97.5])
        rows.append({"Test": t, "n": n, "dDice": dice(plus, np.arange(n)) - dice(base, np.arange(n)), "lo": lo, "hi": hi,
                     "significant_95": bool(lo > 0 or hi < 0)})
    if rows:
        pd.DataFrame(rows).round(2).to_csv(out / "ddr_network_comparison.csv", index=False)
        print(pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cross", "train", "test", "summarize"])
    ap.add_argument("--ddr")
    ap.add_argument("--idrid")
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--variant", choices=list(VARIANTS))
    ap.add_argument("--norms", nargs="+", default=["source", "target"])
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max_minutes", type=float, default=240)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    {"cross": cross, "train": train, "test": test, "summarize": summarize}[args.mode](args)
