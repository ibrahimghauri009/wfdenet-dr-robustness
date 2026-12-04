"""
Interactive Live Demo — WFDENet (Baseline) vs. WFDENet-Plus (Improved)
Diabetic Retinopathy Lesion Segmentation (EX, HE, SE, MA)

Run locally:
    streamlit run demo/app.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

from train import build_model_and_loss
from src.data.preprocessing import apply_fundus_clahe, normalize_fundus
from src.data.stress_test import STRESS_SCENARIOS, apply_stress_scenario
from src.data.idrid_dataset import discover_idrid_samples, LESION_CLASSES, LESION_FULL_NAMES
from src.eval.metrics import render_lesion_overlay, LESION_COLORS


st.set_page_config(
    page_title="WFDENet vs WFDENet-Plus — DR Lesion Segmentation",
    layout="wide",
)

st.title("WFDENet vs. WFDENet-Plus: Diabetic Retinopathy Lesion Segmentation")
st.caption(
    "Side-by-side live comparison on clean and stress-tested fundus images "
    "(Hard Exudates [EX], Haemorrhages [HE], Soft Exudates [SE], Microaneurysms [MA])."
)


@st.cache_resource
def load_model(ckpt_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model, _ = build_model_and_loss(cfg, pretrained_backbone=False)
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device).eval()
    return model, cfg, ckpt.get("image_size", (640, 960)), device


@torch.no_grad()
def predict_image(model, cfg, img_rgb: np.ndarray, img_size, device) -> np.ndarray:
    h, w = img_size
    resized = cv2.resize(img_rgb, (w, h), interpolation=cv2.INTER_LINEAR)
    if cfg.get("use_clahe", False):
        resized = apply_fundus_clahe(resized)
    x = torch.from_numpy(normalize_fundus(resized)).unsqueeze(0).to(device)
    logits = model(x, return_aux=False)
    probs = torch.sigmoid(logits)[0].cpu().numpy()
    return probs


def compute_single_metrics(probs: np.ndarray, gt: np.ndarray, thr: float = 0.5):
    rows = []
    for i, cls in enumerate(LESION_CLASSES):
        p = probs[i] > thr
        g = gt[i] > 0.5
        inter = float(np.sum(p & g))
        pa = float(np.sum(p))
        ga = float(np.sum(g))
        union = pa + ga - inter
        dice = (2 * inter / (pa + ga) * 100.0) if (pa + ga) > 0 else (100.0 if ga == 0 else 0.0)
        iou = (inter / union * 100.0) if union > 0 else (100.0 if ga == 0 else 0.0)
        rows.append({"Lesion": f"{cls} ({LESION_FULL_NAMES[cls]})", "Dice (%)": round(dice, 2), "IoU (%)": round(iou, 2), "GT Pixels": int(ga), "Pred Pixels": int(pa)})
    return pd.DataFrame(rows)


V2_DIR = ROOT.parent / "V2_Option1_Option2_Upgraded" / "checkpoints_v2"
V3_DIR = V2_DIR.parent / "checkpoints_v3"
V1_DIR = ROOT / "checkpoints_fullres"
# name -> (left checkpoint, right checkpoint, left label, right label)
MODEL_PAIRS = {
    "Same network: normal vs. degradation-trained": (
        V1_DIR / "baseline/best_model.pth", V1_DIR / "baseline_robaug/best_model.pth",
        "WFDENet, normal training", "WFDENet, degradation-aware training"),
    "Original baseline vs. WFDENet-Plus (v3)": (
        V1_DIR / "baseline/best_model.pth", V3_DIR / "wfdenet_plus_v3_seed42/best_val_model.pth",
        "WFDENet, normal training", "WFDENet-Plus v3 (robust recipe + new modules)"),
    "Architecture only, identical training (v3)": (
        V3_DIR / "baseline_matched_v3_seed42/best_val_model.pth", V3_DIR / "wfdenet_plus_v3_seed42/best_val_model.pth",
        "WFDENet, robust recipe", "WFDENet-Plus, robust recipe"),
}
BUNDLED_SPLIT = ROOT / "stress_test_split"


def list_test_samples(data_dir: str):
    """IDRiD test samples from the raw dataset if present, else the bundled stress_test_split (640x960)."""
    try:
        return discover_idrid_samples(data_dir, split="test"), "IDRiD (raw)"
    except Exception:
        samples = []
        for p in sorted((BUNDLED_SPLIT / "clean").glob("*.jpg")):
            masks = {c: (BUNDLED_SPLIT / "masks" / f"{p.stem}_{c}.png") for c in LESION_CLASSES}
            samples.append({"id": p.stem, "image": p, "masks": {c: (m if m.exists() else None) for c, m in masks.items()}})
        return samples, "bundled stress_test_split/clean (640x960, upsampled)"


# Sidebar Configuration
with st.sidebar:
    st.header("Configuration")
    pair = st.selectbox("Model pair", list(MODEL_PAIRS.keys()), index=0)
    left_label, right_label = MODEL_PAIRS[pair][2:]
    base_ckpt = st.text_input("Left checkpoint", str(MODEL_PAIRS[pair][0]))
    imp_ckpt = st.text_input("Right checkpoint", str(MODEL_PAIRS[pair][1]))
    data_dir = st.text_input("IDRiD Dataset Directory (optional)", str(ROOT / "data/idrid"))
    threshold = st.slider("Probability Threshold", 0.10, 0.90, 0.50, 0.05)
    scenario = st.selectbox("Stress-Test Degradation", list(STRESS_SCENARIOS.keys()), index=0)
    show_clahe = st.checkbox("Show CLAHE-Enhanced Input", value=False)

    st.markdown("---")
    st.markdown("**Legend**")
    for cls, (r, g, b) in LESION_COLORS.items():
        st.markdown(
            f"<span style='display:inline-block;width:12px;height:12px;background:rgb({r},{g},{b});margin-right:6px;'></span>"
            f"<b>{cls}</b> — {LESION_FULL_NAMES[cls]}",
            unsafe_allow_html=True,
        )

# Check checkpoints
has_base = Path(base_ckpt).exists()
has_imp = Path(imp_ckpt).exists()
if not (has_base and has_imp):
    st.warning(
        "Checkpoints not found at the paths in the sidebar. Expected `checkpoints_fullres/<variant>/best_model.pth` "
        "or `../V2_Option1_Option2_Upgraded/checkpoints_v3/<variant>/best_val_model.pth`."
    )
    st.stop()

base_model, base_cfg, img_size, device = load_model(base_ckpt)
imp_model, imp_cfg, _, _ = load_model(imp_ckpt)

# Input source selection
input_mode = st.radio("Select Input Source", ["IDRiD Test Set Sample", "Upload Custom Fundus Image"], horizontal=True)

img_rgb = None
gt_masks = None

if input_mode == "IDRiD Test Set Sample":
    try:
        samples, source = list_test_samples(data_dir)
        st.caption(f"Test images from: {source}")
        ids = [s["id"] for s in samples]
        selected_id = st.selectbox("Choose IDRiD Test Fundus Image", ids, index=0)
        sample = next(s for s in samples if s["id"] == selected_id)
        img_bgr = cv2.imread(str(sample["image"]))
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_rgb = cv2.resize(img_rgb, (img_size[1], img_size[0]), interpolation=cv2.INTER_LINEAR)

        gt_masks = np.zeros((4, img_size[0], img_size[1]), dtype=np.float32)
        for i, cls in enumerate(LESION_CLASSES):
            mp = sample["masks"].get(cls)
            if mp is not None and Path(mp).exists():
                m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                if m is None:
                    m = np.array(Image.open(mp).convert("L"))
                m = cv2.resize(m, (img_size[1], img_size[0]), interpolation=cv2.INTER_NEAREST)
                gt_masks[i] = (m > 0).astype(np.float32)
    except Exception as e:
        st.error(f"Could not load IDRiD test samples from `{data_dir}`: {e}")
else:
    uploaded = st.file_uploader("Upload Retinal Fundus Image (.jpg / .png)", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        pil_img = Image.open(uploaded).convert("RGB")
        img_rgb = cv2.resize(np.array(pil_img), (img_size[1], img_size[0]), interpolation=cv2.INTER_LINEAR)

if img_rgb is not None:
    degraded_rgb = apply_stress_scenario(img_rgb, scenario, seed=42)
    base_probs = predict_image(base_model, base_cfg, degraded_rgb, img_size, device)
    imp_probs = predict_image(imp_model, imp_cfg, degraded_rgb, img_size, device)

    base_overlay = render_lesion_overlay(degraded_rgb, (base_probs > threshold).astype(np.float32))
    imp_overlay = render_lesion_overlay(degraded_rgb, (imp_probs > threshold).astype(np.float32))

    cols = st.columns(4 if gt_masks is not None else 3)
    with cols[0]:
        disp = apply_fundus_clahe(degraded_rgb) if show_clahe else degraded_rgb
        st.image(disp, caption=f"Input ({scenario})" + (" + CLAHE" if show_clahe else ""), use_container_width=True)
    if gt_masks is not None:
        with cols[1]:
            st.image(render_lesion_overlay(degraded_rgb, gt_masks), caption="Ground Truth", use_container_width=True)
        with cols[2]:
            st.image(base_overlay, caption=left_label, use_container_width=True)
        with cols[3]:
            st.image(imp_overlay, caption=right_label, use_container_width=True)
    else:
        with cols[1]:
            st.image(base_overlay, caption=left_label, use_container_width=True)
        with cols[2]:
            st.image(imp_overlay, caption=right_label, use_container_width=True)

    if gt_masks is not None:
        st.markdown("### Per-Lesion Quantitative Comparison on This Image")
        df_b = compute_single_metrics(base_probs, gt_masks, threshold)
        df_i = compute_single_metrics(imp_probs, gt_masks, threshold)
        merged = pd.DataFrame({
            "Lesion": df_b["Lesion"],
            "Left model Dice (%)": df_b["Dice (%)"],
            "Right model Dice (%)": df_i["Dice (%)"],
            "Dice Gain": (df_i["Dice (%)"] - df_b["Dice (%)"]).round(2),
            "Left model IoU (%)": df_b["IoU (%)"],
            "Right model IoU (%)": df_i["IoU (%)"],
            "GT Pixels": df_b["GT Pixels"],
        })
        st.dataframe(merged, use_container_width=True)
