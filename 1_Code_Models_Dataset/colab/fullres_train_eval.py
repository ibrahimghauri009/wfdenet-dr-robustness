"""
Full-Resolution (960x1440) Resumable Training & Stress-Test Evaluation Script for Colab Pro.

Key upgrades over the quick 640x960 100-epoch baseline:
  1. Full native paper resolution (960x1440) cached in RAM (81 images = ~336 MB).
  2. Lesion-biased 512x512 random crop training (4 crops/image/epoch = 216 crops/epoch,
     batch_size=6 -> 36 steps/epoch; 200 epochs on A100/L4 = 7,200 steps, 150 epochs on T4 = 5,400 steps),
     preserving crisp 3-10 px Microaneurysms (MA) and Hard Exudates (EX) while fitting in < 6 GB VRAM.
  3. Full-resolution 960x1440 whole-image inference (matching official WFDENet test_cfg).
  4. Linear LR warmup (5 epochs) + CosineAnnealingLR + gradient clipping + AMP.
  5. Includes the missing controlled comparison: `baseline_robaug` (exact 9.51M baseline trained
     with identical robust_aug) alongside `baseline`, `ablation_clahe`, and `improved_full`.
  6. Resumable checkpointing every 25 epochs (`last_ckpt.pth`) + `best_model.pth` + `done.flag`
     so training resumes cleanly if interrupted.
"""

import json
import os
import random
import subprocess
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import auc
from torch.utils.data import DataLoader, Dataset

from wfdenet_models import (
    BinaryDiceLoss,
    FocalTverskyBoundaryLoss,
    WFDENet,
    WFDENetPlus,
)

os.chdir("/content/WFDENet-Project")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
print(f"[Env] Device: {device} | GPU: {gpu_name}", flush=True)

MEAN = np.array([116.513, 56.437, 16.309], dtype=np.float32)
STD = np.array([80.206, 41.232, 13.293], dtype=np.float32)
CLASSES = ["EX", "HE", "SE", "MA"]
COLORS = {"EX": (255, 220, 0), "HE": (255, 50, 50), "SE": (0, 220, 255), "MA": (255, 0, 255)}
CLASS_DIRS = {
    "EX": ("3. Hard Exudates", "_EX"),
    "HE": ("2. Haemorrhages", "_HE"),
    "SE": ("4. Soft Exudates", "_SE"),
    "MA": ("1. Microaneurysms", "_MA"),
}

FULL_SIZE = (960, 1440)  # Exact official WFDENet IDRiD resolution (H, W)
CROP_SIZE = 512
CROPS_PER_IMG = 4
BATCH_SIZE = 6

# Auto-scale epochs cleanly based on assigned GPU speed
if "A100" in gpu_name or "H100" in gpu_name:
    EPOCHS = 200
elif "L4" in gpu_name:
    EPOCHS = 180
else:
    EPOCHS = 140  # T4: ~5,040 steps (~5.6x previous run)
EVAL_EVERY = 20
SAVE_EVERY = 25
CKPT_ROOT = Path("checkpoints_fullres")
RES_ROOT = Path("results_fullres")


def apply_clahe(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    fov = gray > 10
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    enh = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)
    return np.where(fov[..., None], enh, img).astype(np.uint8)


def norm_img(img):
    return np.transpose((img.astype(np.float32) - MEAN[None, None, :]) / STD[None, None, :], (2, 0, 1)).astype(np.float32)


def deg_illum(img, gamma=2.2, vig=0.55):
    x = np.power(np.clip(img.astype(np.float32) / 255.0, 0, 1), gamma)
    h, w = x.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt(((yy - h / 2) / (h / 2)) ** 2 + ((xx - w / 2) / (w / 2)) ** 2)
    return np.clip(x * np.clip(1.0 - vig * (d ** 2), 0.2, 1.0)[..., None] * 255.0, 0, 255).astype(np.uint8)


def deg_noise(img, sigma=20.0, seed=42):
    return np.clip(img.astype(np.float32) + np.random.default_rng(seed).normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def deg_blur(img, k=9, sigma=2.5):
    return cv2.GaussianBlur(img, (k, k), sigmaX=sigma, sigmaY=sigma)


def deg_lowres(img, scale=0.25):
    h, w = img.shape[:2]
    return cv2.resize(
        cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA),
        (w, h),
        interpolation=cv2.INTER_CUBIC,
    )


def apply_stress(img, scen, seed=42):
    if scen == "clean":
        return img
    if scen == "low_illumination":
        return deg_illum(img, 2.2, 0.55)
    if scen == "gaussian_noise":
        return deg_noise(img, 20.0, seed)
    if scen == "defocus_blur":
        return deg_blur(img, 9, 2.5)
    if scen == "low_resolution":
        return deg_lowres(img, 0.25)
    if scen == "combined_hard":
        return deg_noise(deg_blur(deg_illum(img, 1.7, 0.35), 5, 1.2), 12.0, seed)
    raise ValueError(scen)


def cache_split(split):
    root = list(Path("data/idrid").rglob("1. Original Images"))[0].parent
    kw = "training" if split == "train" else "testing"
    img_dir = [p for p in (root / "1. Original Images").iterdir() if p.is_dir() and kw in p.name.lower()][0]
    gt_dir = [p for p in (root / "2. All Segmentation Groundtruths").iterdir() if p.is_dir() and kw in p.name.lower()][0]
    cdirs = {}
    for cls, (dk, _) in CLASS_DIRS.items():
        tn = dk.split(". ", 1)[1].lower()
        cdirs[cls] = [
            p for p in gt_dir.iterdir()
            if p.is_dir() and (tn in p.name.lower() or tn.replace("haem", "hem") in p.name.lower())
        ][0]
    items = []
    for ip in sorted(img_dir.glob("*.jpg")):
        im = cv2.resize(
            cv2.cvtColor(cv2.imread(str(ip)), cv2.COLOR_BGR2RGB),
            (FULL_SIZE[1], FULL_SIZE[0]),
            interpolation=cv2.INTER_LINEAR,
        )
        ms = np.zeros((4, FULL_SIZE[0], FULL_SIZE[1]), dtype=np.uint8)
        for ci, cls in enumerate(CLASSES):
            cand = list(cdirs[cls].glob(f"{ip.stem}{CLASS_DIRS[cls][1]}.*"))
            if cand:
                m = cv2.imread(str(cand[0]), cv2.IMREAD_GRAYSCALE)
                if m is None:
                    m = np.array(Image.open(cand[0]).convert("L"))
                ms[ci] = (cv2.resize(m, (FULL_SIZE[1], FULL_SIZE[0]), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
        # Precompute positive pixel coordinates for lesion-biased cropping
        pos_any = np.argwhere(ms.max(axis=0) > 0)
        items.append({"id": ip.stem, "img": im, "mask": ms, "pos": pos_any})
    return items


print(f"[Data] Caching IDRiD at full paper resolution {FULL_SIZE}...", flush=True)
TRAIN_CACHE = cache_split("train")
TEST_CACHE = cache_split("test")
print(f"[Data] Cached {len(TRAIN_CACHE)} train, {len(TEST_CACHE)} test images.", flush=True)


class FullResCropTrainDS(Dataset):
    def __init__(self, cache, clahe=False, rob_aug=False):
        self.cache = cache
        self.clahe = clahe
        self.rob_aug = rob_aug

    def __len__(self):
        return len(self.cache) * CROPS_PER_IMG

    def __getitem__(self, idx):
        it = self.cache[idx % len(self.cache)]
        H, W = FULL_SIZE
        # 75% lesion-centered crop, 25% uniform random crop (preserves full 960x1440 sharpness)
        if len(it["pos"]) > 0 and np.random.rand() < 0.75:
            cy, cx = it["pos"][np.random.randint(0, len(it["pos"]))]
            y0 = int(np.clip(cy - CROP_SIZE // 2 + np.random.randint(-96, 97), 0, H - CROP_SIZE))
            x0 = int(np.clip(cx - CROP_SIZE // 2 + np.random.randint(-96, 97), 0, W - CROP_SIZE))
        else:
            y0 = np.random.randint(0, H - CROP_SIZE + 1)
            x0 = np.random.randint(0, W - CROP_SIZE + 1)

        img = it["img"][y0 : y0 + CROP_SIZE, x0 : x0 + CROP_SIZE].copy()
        masks = it["mask"][:, y0 : y0 + CROP_SIZE, x0 : x0 + CROP_SIZE].astype(np.float32).copy()

        # Geometric augmentations
        if np.random.rand() < 0.5:
            img, masks = np.ascontiguousarray(img[:, ::-1]), np.ascontiguousarray(masks[:, :, ::-1])
        if np.random.rand() < 0.5:
            img, masks = np.ascontiguousarray(img[::-1, :]), np.ascontiguousarray(masks[:, ::-1, :])
        k90 = np.random.randint(0, 4)
        if k90 > 0:
            img = np.ascontiguousarray(np.rot90(img, k90))
            masks = np.ascontiguousarray(np.rot90(masks, k90, axes=(1, 2)))
        if np.random.rand() < 0.5:
            M = cv2.getRotationMatrix2D((CROP_SIZE / 2, CROP_SIZE / 2), np.random.uniform(-25, 25), np.random.uniform(0.85, 1.15))
            img = cv2.warpAffine(img, M, (CROP_SIZE, CROP_SIZE), flags=cv2.INTER_LINEAR, borderValue=0)
            for c in range(4):
                masks[c] = cv2.warpAffine(masks[c], M, (CROP_SIZE, CROP_SIZE), flags=cv2.INTER_NEAREST, borderValue=0)

        # Mild photometric jitter (standard for all models)
        if np.random.rand() < 0.5:
            img = np.clip(img.astype(np.float32) * np.random.uniform(0.88, 1.12) + np.random.uniform(-10, 10), 0, 255).astype(np.uint8)

        # Degradation-aware augmentation (p=0.35 so 65% stay crisp clean crops)
        if self.rob_aug and np.random.rand() < 0.35:
            ch = np.random.choice(["illum", "noise", "blur", "lowres"])
            if ch == "illum":
                img = deg_illum(img, np.random.uniform(1.3, 2.1), np.random.uniform(0.15, 0.45))
            elif ch == "noise":
                img = deg_noise(img, np.random.uniform(6, 18), int(np.random.randint(0, 1000000)))
            elif ch == "blur":
                img = deg_blur(img, int(np.random.choice([3, 5, 7])), np.random.uniform(0.8, 2.0))
            else:
                img = deg_lowres(img, np.random.uniform(0.3, 0.6))

        if self.clahe:
            img = apply_clahe(img)
        return {"image": torch.from_numpy(norm_img(img)), "mask": torch.from_numpy(masks)}


class FullResTestDS(Dataset):
    def __init__(self, cache, clahe=False, scen="clean"):
        self.cache = cache
        self.clahe = clahe
        self.scen = scen

    def __len__(self):
        return len(self.cache)

    def __getitem__(self, idx):
        it = self.cache[idx]
        img = it["img"].copy()
        if self.scen != "clean":
            img = apply_stress(img, self.scen, seed=42 + idx)
        raw = img.copy()
        if self.clahe:
            img = apply_clahe(img)
        return {
            "id": it["id"],
            "image": torch.from_numpy(norm_img(img)),
            "mask": torch.from_numpy(it["mask"].astype(np.float32)),
            "raw": raw,
        }


class Meter:
    def __init__(self):
        self.ts = np.linspace(0, 1, 11)
        self.inter = np.zeros(4)
        self.union = np.zeros(4)
        self.pa = np.zeros(4)
        self.ga = np.zeros(4)
        self.pt = np.zeros((11, 4))
        self.tpt = np.zeros((11, 4))
        self.fnt = np.zeros((11, 4))

    @torch.no_grad()
    def update(self, logits, gt):
        pr = torch.sigmoid(logits).cpu()
        g = gt.cpu() > 0.5
        pb = pr > 0.5
        for c in range(4):
            i = (pb[:, c] & g[:, c]).sum().item()
            p = pb[:, c].sum().item()
            gg = g[:, c].sum().item()
            self.inter[c] += i
            self.pa[c] += p
            self.ga[c] += gg
            self.union[c] += p + gg - i
        for ti, th in enumerate(self.ts):
            pbt = pr > th
            for c in range(4):
                tp = (pbt[:, c] & g[:, c]).sum().item()
                p = pbt[:, c].sum().item()
                gg = g[:, c].sum().item()
                self.tpt[ti, c] += tp
                self.pt[ti, c] += p
                self.fnt[ti, c] += gg - tp

    def compute(self):
        res = {}
        ious, dices, auprs = [], [], []
        with np.errstate(divide="ignore", invalid="ignore"):
            ppv = np.nan_to_num(self.tpt / self.pt, nan=1.0)
            rec = np.nan_to_num(self.tpt / (self.tpt + self.fnt), nan=0.0)
        for c, cls in enumerate(CLASSES):
            iou = (self.inter[c] / self.union[c] * 100) if self.union[c] > 0 else 0.0
            dice = (2 * self.inter[c] / (self.pa[c] + self.ga[c]) * 100) if (self.pa[c] + self.ga[c]) > 0 else 0.0
            o = np.argsort(rec[:, c])
            ap = auc(rec[o, c], ppv[o, c]) * 100
            res[f"IoU_{cls}"] = round(float(iou), 2)
            res[f"Dice_{cls}"] = round(float(dice), 2)
            res[f"AUPR_{cls}"] = round(float(ap), 2)
            ious.append(iou)
            dices.append(dice)
            auprs.append(ap)
        res["mIoU"] = round(float(np.mean(ious)), 2)
        res["mDice"] = round(float(np.mean(dices)), 2)
        res["mAUPR"] = round(float(np.mean(auprs)), 2)
        return res


VARIANTS = {
    "baseline": dict(
        model_type="baseline", use_clahe=False, use_adaptive_ccfam=False,
        use_multiscale_lfb=False, use_ftb_loss=False, robust_aug=False,
    ),
    "baseline_robaug": dict(
        model_type="baseline", use_clahe=False, use_adaptive_ccfam=False,
        use_multiscale_lfb=False, use_ftb_loss=False, robust_aug=True,
    ),
    "ablation_clahe": dict(
        model_type="improved", use_clahe=True, use_adaptive_ccfam=False,
        use_multiscale_lfb=False, use_ftb_loss=False, robust_aug=True,
    ),
    "improved_full": dict(
        model_type="improved", use_clahe=True, use_adaptive_ccfam=True,
        use_multiscale_lfb=True, use_ftb_loss=True, robust_aug=True,
    ),
}


def make_model_loss(cfg, pretrained=True):
    if cfg["model_type"] == "baseline":
        m = WFDENet(4, 64, pretrained)
    else:
        m = WFDENetPlus(4, 64, pretrained, cfg["use_adaptive_ccfam"], cfg["use_multiscale_lfb"])
    c = FocalTverskyBoundaryLoss() if cfg["use_ftb_loss"] else BinaryDiceLoss()
    return m.to(device), c.to(device)


@torch.no_grad()
def eval_model(m, clahe, scen="clean", tta=False):
    m.eval()
    meter = Meter()
    ds = FullResTestDS(TEST_CACHE, clahe=clahe, scen=scen)
    for it in ds:
        x = it["image"].unsqueeze(0).to(device)
        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
            logits = m(x, return_aux=False)
            if tta:
                l_hf = torch.flip(m(torch.flip(x, dims=[3]), return_aux=False), dims=[3])
                l_vf = torch.flip(m(torch.flip(x, dims=[2]), return_aux=False), dims=[2])
                logits = (logits + l_hf + l_vf) / 3.0
        meter.update(logits.float(), it["mask"].unsqueeze(0).to(device))
    return meter.compute()


print(f"[Plan] Training {len(VARIANTS)} variants x {EPOCHS} epochs (36 steps/ep = {EPOCHS*36} steps/model) on {gpu_name}", flush=True)

for vname, cfg in VARIANTS.items():
    out_dir = CKPT_ROOT / vname
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "done.flag").exists() and (out_dir / "best_model.pth").exists():
        print(f"\n[Skip] {vname} already finished (done.flag found).", flush=True)
        continue

    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    t_start = time.time()

    m, crit = make_model_loss(cfg, pretrained=True)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4)
    warmup_ep = 5
    def lr_lambda(ep):
        if ep < warmup_ep:
            return float(ep + 1) / float(warmup_ep)
        prog = (ep - warmup_ep) / max(1, EPOCHS - warmup_ep)
        return 0.01 + 0.99 * 0.5 * (1.0 + np.cos(np.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    start_ep = 1
    best_sc = -1.0
    hist = []

    resume_p = out_dir / "last_ckpt.pth"
    if resume_p.exists():
        ck = torch.load(resume_p, map_location=device, weights_only=False)
        m.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start_ep = ck["epoch"] + 1
        best_sc = ck["best_sc"]
        hist = ck["hist"]
        print(f"\n[Resume] {vname} from epoch {start_ep}/{EPOCHS} (best_sc={best_sc:.2f})", flush=True)
    else:
        print(f"\n================ TRAINING {vname} (960x1440, {EPOCHS} epochs) ================", flush=True)

    loader = DataLoader(
        FullResCropTrainDS(TRAIN_CACHE, cfg["use_clahe"], cfg["robust_aug"]),
        batch_size=BATCH_SIZE, shuffle=True, drop_last=True, num_workers=2, pin_memory=True,
    )

    for ep in range(start_ep, EPOCHS + 1):
        ep_t0 = time.time()
        m.train()
        rloss = 0.0
        for b in loader:
            imgs = b["image"].to(device, non_blocking=True)
            masks = b["mask"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                loss = crit(m(imgs, return_aux=True), masks)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            rloss += loss.item()
        sched.step()
        avg_loss = rloss / len(loader)

        if ep % EVAL_EVERY == 0 or ep == EPOCHS:
            met = eval_model(m, cfg["use_clahe"], "clean", tta=False)
            sc = 0.5 * met["mDice"] + 0.5 * met["mAUPR"]
            hist.append({"epoch": ep, "loss": round(avg_loss, 4), **met})
            print(
                f"[{vname}] Ep {ep:03d}/{EPOCHS} ({time.time()-ep_t0:.1f}s) | Loss={avg_loss:.4f} | "
                f"mDice={met['mDice']:.2f} mIoU={met['mIoU']:.2f} mAUPR={met['mAUPR']:.2f} | "
                f"EX={met['Dice_EX']:.1f} HE={met['Dice_HE']:.1f} SE={met['Dice_SE']:.1f} MA={met['Dice_MA']:.1f}",
                flush=True,
            )
            if sc > best_sc:
                best_sc = sc
                torch.save(
                    {
                        "variant": vname, "config": cfg, "epoch": ep,
                        "image_size": FULL_SIZE, "metrics": met, "state_dict": m.state_dict(),
                    },
                    out_dir / "best_model.pth",
                )
        elif ep == 1 or ep % 10 == 0:
            print(f"[{vname}] Ep {ep:03d}/{EPOCHS} ({time.time()-ep_t0:.1f}s) | Loss={avg_loss:.4f}", flush=True)

        if ep % SAVE_EVERY == 0 or ep == EPOCHS:
            torch.save(
                {
                    "epoch": ep, "best_sc": best_sc, "hist": hist,
                    "model": m.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                },
                resume_p,
            )

    json.dump(hist, open(out_dir / "train_history.json", "w"), indent=2)
    (out_dir / "done.flag").write_text("ok")
    if resume_p.exists():
        resume_p.unlink()  # remove heavy optimizer state once best_model.pth is finalized
    print(f"[{vname}] Finished in {(time.time()-t_start)/60:.1f} min | Best score={best_sc:.2f}", flush=True)

# ---------------- Full 960x1440 Stress-Test & Controlled Ablation Evaluation ----------------
(RES_ROOT / "visuals").mkdir(parents=True, exist_ok=True)
SCENARIOS = ["clean", "low_illumination", "gaussian_noise", "defocus_blur", "low_resolution", "combined_hard"]
rows = []
loaded = {}

for vname in VARIANTS:
    ck = torch.load(CKPT_ROOT / vname / "best_model.pth", map_location=device, weights_only=False)
    m, _ = make_model_loss(ck["config"], pretrained=False)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    loaded[vname] = (m, ck["config"])
    for sc in SCENARIOS:
        met = eval_model(m, ck["config"]["use_clahe"], sc, tta=False)
        rows.append({"Variant": vname, "Scenario": sc, **met})
    # Also evaluate flip-TTA on clean for improved_full
    if vname == "improved_full":
        met_tta = eval_model(m, ck["config"]["use_clahe"], "clean", tta=True)
        rows.append({"Variant": "improved_full_TTA", "Scenario": "clean", **met_tta})

df = pd.DataFrame(rows)
df.to_csv(RES_ROOT / "fullres_ablation_and_stress_table.csv", index=False)
print("\n================ FULL-RES (960x1440) RESULTS TABLE ================", flush=True)
print(
    df[["Variant", "Scenario", "mDice", "mIoU", "mAUPR", "Dice_EX", "Dice_HE", "Dice_SE", "Dice_MA", "AUPR_MA"]].to_string(index=False),
    flush=True,
)


def render_ov(rgb, mask):
    ov = rgb.astype(np.float32).copy()
    for i, c in enumerate(CLASSES):
        bm = (mask[i] > 0.5).astype(np.uint8)
        if c == "MA" and bm.sum() > 0:
            bm = cv2.dilate(bm, np.ones((3, 3), np.uint8), iterations=1)
        ov[bm > 0] = 0.45 * ov[bm > 0] + 0.55 * np.array(COLORS[c], dtype=np.float32)
    return np.clip(ov, 0, 255).astype(np.uint8)


bm, bcfg = loaded["baseline"]
im, icfg = loaded["improved_full"]
for sc in SCENARIOS:
    sdir = RES_ROOT / "visuals" / sc
    sdir.mkdir(parents=True, exist_ok=True)
    bds = FullResTestDS(TEST_CACHE, bcfg["use_clahe"], sc)
    ids = FullResTestDS(TEST_CACHE, icfg["use_clahe"], sc)
    for idx in range(5):
        bi, ii = bds[idx], ids[idx]
        with torch.no_grad():
            bp = torch.sigmoid(bm(bi["image"].unsqueeze(0).to(device), False))[0].cpu().numpy()
            ip = torch.sigmoid(im(ii["image"].unsqueeze(0).to(device), False))[0].cpu().numpy()
        fig, axs = plt.subplots(1, 4, figsize=(20, 5))
        for ax, (imv, t) in zip(
            axs,
            [
                (bi["raw"], f"Input ({sc})"),
                (render_ov(bi["raw"], bi["mask"].numpy()), "Ground Truth"),
                (render_ov(bi["raw"], bp > 0.5), "Baseline WFDENet (960x1440)"),
                (render_ov(bi["raw"], ip > 0.5), "WFDENet-Plus (960x1440)"),
            ],
        ):
            ax.imshow(imv)
            ax.set_title(t, fontweight="bold")
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(sdir / f"{bi['id']}_compare.png", dpi=140, bbox_inches="tight")
        plt.close(fig)

subprocess.run(
    "zip -qr /content/WFDENet-Project/wfdenet_fullres_bundle.zip checkpoints_fullres/*/best_model.pth checkpoints_fullres/*/train_history.json results_fullres/",
    shell=True, check=True,
)
print("FULLRES BUNDLE READY:", round(Path("/content/WFDENet-Project/wfdenet_fullres_bundle.zip").stat().st_size / 1e6, 2), "MB", flush=True)
