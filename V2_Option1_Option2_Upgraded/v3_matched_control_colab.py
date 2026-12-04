"""
v3 — Training-matched control + leakage-free checkpoint selection (Colab GPU script).

Fixes the two methodological problems a reviewer will raise about v2:

  1. CONFOUNDED COMPARISON. In v2, `baseline_v2` was trained WITHOUT RobAug, EMA and the
     balanced loss, while `wfdenet_plus_v2` had all three plus the new architecture. The v1
     control (`baseline_robaug`) already showed RobAug alone explains most stress-test gains.
     -> `baseline_matched_v3` = official WFDENet architecture + the *identical* training recipe
        of WFDENet-Plus v2 (RobAug, EMA 0.995, BalancedFTBLoss, 768 crops). The only
        difference between the two v3 variants is the architecture.

  2. TEST-SET MODEL SELECTION. v1/v2 picked `best_model.pth` by clean *test* score. For
     wfdenet_plus_v2 this picked epoch 90 (66.36 mDice) while the final epoch 300 scored 63.36,
     i.e. ~3 points of the reported clean gain comes from selecting on the test set.
     -> 8 of the 54 training images are held out as a validation split; checkpoints are chosen
        on validation only, and the last checkpoint is also reported.

Run on Colab from the folder that holds `wfdenet_models.py` and `data/idrid/`
(same layout as v2):   !python v3_matched_control_colab.py
Budget: 150 epochs x 40 steps = 6,000 steps/variant (wfdenet_plus_v2 peaked at ~3,600 steps).
Rough T4 time: ~1 h per variant. Resumable every 25 epochs.

Afterwards, evaluate ALL checkpoints with the exact protocol + held-out corruptions + bootstrap CIs:
    !python ../1_Code_Models_Dataset/robustness_eval.py --data_dir data/idrid
"""

import copy
import json
import os
import random
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import auc
from torch.utils.data import DataLoader, Dataset

from wfdenet_models import WFDENet, WFDENetPlus

if Path("/content/WFDENet-Project").exists():
    os.chdir("/content/WFDENet-Project")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[v3] device={device} {torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''}", flush=True)

MEAN = np.array([116.513, 56.437, 16.309], dtype=np.float32)
STD = np.array([80.206, 41.232, 13.293], dtype=np.float32)
CLASSES = ["EX", "HE", "SE", "MA"]
CLASS_DIRS = {"EX": ("3. Hard Exudates", "_EX"), "HE": ("2. Haemorrhages", "_HE"),
              "SE": ("4. Soft Exudates", "_SE"), "MA": ("1. Microaneurysms", "_MA")}
FULL_SIZE = (960, 1440)
CROP_SIZE, CROPS_PER_IMG, BATCH_SIZE = 768, 3, 4
EPOCHS = int(os.environ.get("V3_EPOCHS", 150))
EVAL_EVERY, SAVE_EVERY = 10, 25
SEED = int(os.environ.get("V3_SEED", 42))
CKPT_ROOT, RES_ROOT = Path("checkpoints_v3"), Path("results_v3")


# ----------------------------- loss / EMA (identical to v2) -----------------------------
class BalancedFTBLoss(nn.Module):
    def __init__(self, alpha=0.40, beta=0.60, gamma=1.20, class_weights=(1.0, 1.15, 1.15, 1.50),
                 boundary_weight=0.15, aux_weight=0.40, eps=1e-5):
        super().__init__()
        self.alpha, self.beta, self.gamma = alpha, beta, gamma
        self.bw, self.aw, self.eps = boundary_weight, aux_weight, eps
        w = torch.tensor(class_weights, dtype=torch.float32)
        self.register_buffer("cw", w / w.mean())
        self.register_buffer("sx", torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3))
        self.register_buffer("sy", torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]]).view(1, 1, 3, 3))

    def _s(self, logits, target, use_b=True):
        probs, tf = torch.sigmoid(logits), target.float()
        tot = 0.0
        for i in range(probs.shape[1]):
            p, t = probs[:, i].flatten(1), tf[:, i].flatten(1)
            tp, fp, fn = (p * t).sum(1), (p * (1 - t)).sum(1), ((1 - p) * t).sum(1)
            dice = (2 * tp + self.eps) / ((p * p).sum(1) + (t * t).sum(1) + self.eps)
            tv = (tp + self.eps) / (tp + self.alpha * fp + self.beta * fn + self.eps)
            tot = tot + self.cw[i] * (0.65 * (1 - dice).mean() + 0.35 * torch.pow(1 - tv, self.gamma).mean())
        loss = tot / probs.shape[1]
        if use_b and self.bw > 0:
            with torch.no_grad():
                b, c, h, w = tf.shape
                tr = tf.reshape(b * c, 1, h, w)
                edge = (torch.sqrt(F.conv2d(tr, self.sx, padding=1) ** 2 + F.conv2d(tr, self.sy, padding=1) ** 2 + 1e-8) > 0.1).float().reshape(b, c, h, w)
                pw = 1.0 + 3.0 * edge + 1.5 * tf
            loss = loss + self.bw * F.binary_cross_entropy_with_logits(logits, tf, weight=pw, reduction="mean")
        return loss

    def forward(self, out, target):
        if isinstance(out, dict):
            return self._s(out["main"], target) + self.aw * (self._s(out["hfb"], target) + self._s(out["lfb"], target, False))
        return self._s(out, target)


class ModelEMA:
    def __init__(self, model, decay=0.995):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1 - self.decay)
            else:
                v.copy_(msd[k])


# ----------------------------- data (identical maths to v2) -----------------------------
def norm_img(img):
    return np.transpose((img.astype(np.float32) - MEAN) / STD, (2, 0, 1)).astype(np.float32)


def deg_illum(img, gamma=2.2, vig=0.55):
    x = np.power(np.clip(img.astype(np.float32) / 255.0, 0, 1), gamma)
    h, w = x.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt(((yy - h / 2) / (h / 2)) ** 2 + ((xx - w / 2) / (w / 2)) ** 2)
    return np.clip(x * np.clip(1.0 - vig * d ** 2, 0.2, 1.0)[..., None] * 255.0, 0, 255).astype(np.uint8)


def deg_noise(img, sigma=20.0, seed=42):
    return np.clip(img.astype(np.float32) + np.random.default_rng(seed).normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def deg_blur(img, k=9, sigma=2.5):
    return cv2.GaussianBlur(img, (k, k), sigmaX=sigma, sigmaY=sigma)


def deg_lowres(img, scale=0.25):
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def apply_stress(img, scen, seed=42):
    return {"clean": lambda: img,
            "low_illumination": lambda: deg_illum(img, 2.2, 0.55),
            "gaussian_noise": lambda: deg_noise(img, 20.0, seed),
            "defocus_blur": lambda: deg_blur(img, 9, 2.5),
            "low_resolution": lambda: deg_lowres(img, 0.25),
            "combined_hard": lambda: deg_noise(deg_blur(deg_illum(img, 1.7, 0.35), 5, 1.2), 12.0, seed)}[scen]()


def cache_split(split):
    root = list(Path("data/idrid").rglob("1. Original Images"))[0].parent
    kw = "training" if split == "train" else "testing"
    img_dir = [p for p in (root / "1. Original Images").iterdir() if p.is_dir() and kw in p.name.lower()][0]
    gt_dir = [p for p in (root / "2. All Segmentation Groundtruths").iterdir() if p.is_dir() and kw in p.name.lower()][0]
    cdirs = {}
    for cls, (dk, _) in CLASS_DIRS.items():
        tn = dk.split(". ", 1)[1].lower()
        cdirs[cls] = [p for p in gt_dir.iterdir() if p.is_dir() and (tn in p.name.lower() or tn.replace("haem", "hem") in p.name.lower())][0]
    items = []
    for ip in sorted(img_dir.glob("*.jpg")):
        im = cv2.resize(cv2.cvtColor(cv2.imread(str(ip)), cv2.COLOR_BGR2RGB), (FULL_SIZE[1], FULL_SIZE[0]), interpolation=cv2.INTER_LINEAR)
        ms = np.zeros((4, *FULL_SIZE), np.uint8)
        for ci, cls in enumerate(CLASSES):
            cand = list(cdirs[cls].glob(f"{ip.stem}{CLASS_DIRS[cls][1]}.*"))
            if cand:
                m = cv2.imread(str(cand[0]), cv2.IMREAD_GRAYSCALE)
                if m is None:
                    m = np.array(Image.open(cand[0]).convert("L"))
                ms[ci] = cv2.resize(m, (FULL_SIZE[1], FULL_SIZE[0]), interpolation=cv2.INTER_NEAREST) > 0
        items.append({"id": ip.stem, "img": im, "mask": ms, "pos": np.argwhere(ms.max(0) > 0)})
    return items


ALL_TRAIN = cache_split("train")
TEST_CACHE = cache_split("test")
# Fixed, pre-registered validation split: every 7th training image starting at index 3 (8 images).
VAL_IDX = list(range(3, len(ALL_TRAIN), 7))
VAL_CACHE = [ALL_TRAIN[i] for i in VAL_IDX]
TRAIN_CACHE = [it for i, it in enumerate(ALL_TRAIN) if i not in VAL_IDX]
print(f"[v3 data] train={len(TRAIN_CACHE)} val={len(VAL_CACHE)} ({[it['id'] for it in VAL_CACHE]}) "
      f"test={len(TEST_CACHE)} | val images with SE: {sum(int(it['mask'][2].any()) for it in VAL_CACHE)}", flush=True)


class CropTrainDS(Dataset):
    def __init__(self, cache, rob_aug):
        self.cache, self.rob_aug = cache, rob_aug

    def __len__(self):
        return len(self.cache) * CROPS_PER_IMG

    def __getitem__(self, idx):
        it = self.cache[idx % len(self.cache)]
        H, W = FULL_SIZE
        if len(it["pos"]) and np.random.rand() < 0.70:
            cy, cx = it["pos"][np.random.randint(len(it["pos"]))]
            y0 = int(np.clip(cy - CROP_SIZE // 2 + np.random.randint(-96, 97), 0, H - CROP_SIZE))
            x0 = int(np.clip(cx - CROP_SIZE // 2 + np.random.randint(-96, 97), 0, W - CROP_SIZE))
        else:
            y0, x0 = np.random.randint(0, H - CROP_SIZE + 1), np.random.randint(0, W - CROP_SIZE + 1)
        img = it["img"][y0:y0 + CROP_SIZE, x0:x0 + CROP_SIZE].copy()
        masks = it["mask"][:, y0:y0 + CROP_SIZE, x0:x0 + CROP_SIZE].astype(np.float32).copy()
        if np.random.rand() < 0.5:
            img, masks = np.ascontiguousarray(img[:, ::-1]), np.ascontiguousarray(masks[:, :, ::-1])
        if np.random.rand() < 0.5:
            img, masks = np.ascontiguousarray(img[::-1]), np.ascontiguousarray(masks[:, ::-1])
        k90 = np.random.randint(4)
        if k90:
            img, masks = np.ascontiguousarray(np.rot90(img, k90)), np.ascontiguousarray(np.rot90(masks, k90, axes=(1, 2)))
        if np.random.rand() < 0.5:
            M = cv2.getRotationMatrix2D((CROP_SIZE / 2, CROP_SIZE / 2), np.random.uniform(-25, 25), np.random.uniform(0.85, 1.15))
            img = cv2.warpAffine(img, M, (CROP_SIZE, CROP_SIZE), flags=cv2.INTER_LINEAR, borderValue=0)
            for c in range(4):
                masks[c] = cv2.warpAffine(masks[c], M, (CROP_SIZE, CROP_SIZE), flags=cv2.INTER_NEAREST, borderValue=0)
        if np.random.rand() < 0.5:
            img = np.clip(img.astype(np.float32) * np.random.uniform(0.88, 1.12) + np.random.uniform(-10, 10), 0, 255).astype(np.uint8)
        if self.rob_aug and np.random.rand() < 0.35:
            ch = np.random.choice(["illum", "noise", "blur", "lowres"])
            if ch == "illum":
                img = deg_illum(img, np.random.uniform(1.3, 2.2), np.random.uniform(0.15, 0.50))
            elif ch == "noise":
                img = deg_noise(img, np.random.uniform(6, 20), int(np.random.randint(0, 1_000_000)))
            elif ch == "blur":
                img = deg_blur(img, int(np.random.choice([3, 5, 7])), np.random.uniform(0.8, 2.2))
            else:
                img = deg_lowres(img, np.random.uniform(0.28, 0.6))
        return {"image": torch.from_numpy(norm_img(img)), "mask": torch.from_numpy(masks)}


class Meter:
    """Official WFDENet protocol: global pixels, Dice/IoU @0.5, 11-threshold AUPR."""

    def __init__(self):
        self.ts = np.linspace(0, 1, 11)
        self.tp, self.pp, self.g = np.zeros((11, 4)), np.zeros((11, 4)), np.zeros(4)

    @torch.no_grad()
    def update(self, logits, gt):
        pr, g = torch.sigmoid(logits.float()).cpu(), gt.cpu() > 0.5
        self.g += g.flatten(2).sum((0, 2)).numpy()
        for ti, th in enumerate(self.ts):
            pb = pr > th
            self.tp[ti] += (pb & g).flatten(2).sum((0, 2)).numpy()
            self.pp[ti] += pb.flatten(2).sum((0, 2)).numpy()

    def compute(self):
        inter, pa = self.tp[5], self.pp[5]
        with np.errstate(divide="ignore", invalid="ignore"):
            dice = np.where(pa + self.g > 0, 2 * inter / (pa + self.g), 0) * 100
            iou = np.where(pa + self.g - inter > 0, inter / (pa + self.g - inter), 0) * 100
            ppv = np.nan_to_num(self.tp / self.pp, nan=1.0)
            rec = np.nan_to_num(self.tp / self.g[None], nan=0.0)
        ap = [auc(np.sort(rec[:, c]), ppv[np.argsort(rec[:, c]), c]) * 100 for c in range(4)]
        res = {f"Dice_{c}": round(float(dice[i]), 2) for i, c in enumerate(CLASSES)}
        res.update({f"AUPR_{c}": round(float(ap[i]), 2) for i, c in enumerate(CLASSES)})
        res.update(mDice=round(float(dice.mean()), 2), mIoU=round(float(iou.mean()), 2), mAUPR=round(float(np.mean(ap)), 2))
        return res


@torch.no_grad()
def evaluate(m, cache, scen="clean"):
    m.eval()
    meter = Meter()
    for i, it in enumerate(cache):
        img = apply_stress(it["img"], scen, 42 + i) if scen != "clean" else it["img"]
        x = torch.from_numpy(norm_img(img)).unsqueeze(0).to(device)
        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
            logits = m(x, return_aux=False)
        meter.update(logits, torch.from_numpy(it["mask"].astype(np.float32)).unsqueeze(0))
    return meter.compute()


# The ONLY difference between the two variants is the architecture.
RECIPE = dict(use_clahe=False, use_ftb_loss=True, robust_aug=True, use_ema=True)
VARIANTS = {
    "baseline_matched_v3": dict(model_type="baseline", use_adaptive_ccfam=False, use_multiscale_lfb=False, **RECIPE),
    "wfdenet_plus_v3": dict(model_type="improved", use_adaptive_ccfam=True, use_multiscale_lfb=True, **RECIPE),
}
if os.environ.get("V3_ONLY"):
    VARIANTS = {k: v for k, v in VARIANTS.items() if k in os.environ["V3_ONLY"].split(",")}


def build(cfg, pretrained=True):
    m = WFDENet(4, 64, pretrained) if cfg["model_type"] == "baseline" else \
        WFDENetPlus(4, 64, pretrained, cfg["use_adaptive_ccfam"], cfg["use_multiscale_lfb"])
    return m.to(device)


def save(path, vname, cfg, ep, met, state):
    torch.save({"variant": vname, "config": cfg, "epoch": ep, "image_size": FULL_SIZE, "metrics": met,
                "selection": path.stem, "val_ids": [it["id"] for it in VAL_CACHE], "state_dict": state}, path)


for vname, cfg in VARIANTS.items():
    out = CKPT_ROOT / f"{vname}_seed{SEED}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "done.flag").exists():
        print(f"[skip] {vname} done", flush=True)
        continue
    torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
    m, crit = build(cfg), BalancedFTBLoss().to(device)
    ema = ModelEMA(m, 0.995)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda ep: (ep + 1) / 10 if ep < 10 else 0.01 + 0.99 * 0.5 * (1 + np.cos(np.pi * (ep - 10) / max(1, EPOCHS - 10))))
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
    start, best, hist = 1, -1.0, []
    rp = out / "last_ckpt.pth"
    if rp.exists():
        ck = torch.load(rp, map_location=device, weights_only=False)
        m.load_state_dict(ck["model"]); ema.ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        start, best, hist = ck["epoch"] + 1, ck["best"], ck["hist"]
        print(f"[resume] {vname} @ epoch {start}", flush=True)
    loader = DataLoader(CropTrainDS(TRAIN_CACHE, cfg["robust_aug"]), batch_size=BATCH_SIZE, shuffle=True,
                        drop_last=True, num_workers=int(os.environ.get("V3_WORKERS", 2)), pin_memory=True)
    t0 = time.time()
    for ep in range(start, EPOCHS + 1):
        m.train()
        tot = 0.0
        for b in loader:
            x, y = b["image"].to(device, non_blocking=True), b["mask"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                loss = crit(m(x, return_aux=True), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
            scaler.step(opt); scaler.update(); ema.update(m)
            tot += loss.item()
        sched.step()
        if ep % EVAL_EVERY == 0 or ep == EPOCHS:
            net = ema.ema if ep >= 30 else m
            met = evaluate(net, VAL_CACHE, "clean")  # VALIDATION ONLY — the test set is never looked at here
            sc = 0.5 * met["mDice"] + 0.5 * met["mAUPR"]
            hist.append({"epoch": ep, "loss": round(tot / len(loader), 4), **{f"val_{k}": v for k, v in met.items()}})
            print(f"[{vname}] ep {ep:03d} loss={tot / len(loader):.4f} VAL mDice={met['mDice']:.2f} mAUPR={met['mAUPR']:.2f} "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)
            if sc > best:
                best = sc
                save(out / "best_val_model.pth", vname, cfg, ep, met, net.state_dict())
        if ep % SAVE_EVERY == 0 or ep == EPOCHS:
            torch.save({"epoch": ep, "best": best, "hist": hist, "model": m.state_dict(), "ema": ema.ema.state_dict(),
                        "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict()}, rp)
    save(out / "last_model.pth", vname, cfg, EPOCHS, hist[-1], ema.ema.state_dict())
    json.dump(hist, open(out / "train_history.json", "w"), indent=2)
    (out / "done.flag").write_text("ok")
    rp.unlink(missing_ok=True)

# ----------------------------- test evaluation (once, after training) -----------------------------
RES_ROOT.mkdir(exist_ok=True)
rows = []
for vname, cfg in VARIANTS.items():
    for sel in ["best_val_model", "last_model"]:
        p = CKPT_ROOT / f"{vname}_seed{SEED}" / f"{sel}.pth"
        ck = torch.load(p, map_location=device, weights_only=False)
        m = build(ck["config"], pretrained=False)
        m.load_state_dict(ck["state_dict"])
        for scen in ["clean", "low_illumination", "gaussian_noise", "defocus_blur", "low_resolution", "combined_hard"]:
            rows.append({"Variant": vname, "Selection": sel, "Epoch": ck["epoch"], "Seed": SEED, "Scenario": scen,
                         **evaluate(m, TEST_CACHE, scen)})
df = pd.DataFrame(rows)
tag = f"_{os.environ['V3_ONLY'].replace(',', '+')}" if os.environ.get("V3_ONLY") else ""  # parallel runs (one per GPU) must not overwrite each other
df.to_csv(RES_ROOT / f"v3_results_seed{SEED}{tag}.csv", index=False)
print(df[["Variant", "Selection", "Epoch", "Scenario", "mDice", "mIoU", "mAUPR", "Dice_MA"]].to_string(index=False), flush=True)
