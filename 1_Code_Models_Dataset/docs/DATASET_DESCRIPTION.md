# Dataset Description & Stress-Test Protocol (Section 3.2)

## 1. Data Sources
- **Primary Benchmark Dataset:** Indian Diabetic Retinopathy Image Dataset (**IDRiD**), Task A: Pixel-Level Lesion Segmentation (Porwal et al., *IEEE ISBI 2018 Challenge*).
- **Public Archive Link:** Official Zenodo mirror (`record 17219542`, `A. Segmentation.zip`, 584.3 MB):
  `https://zenodo.org/api/records/17219542/files/A.%20Segmentation.zip/content`
- **Original Source:** IEEE DataPort — `https://ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid`

- **Second dataset (cross-dataset test and extra training runs): DDR** (Li et al., *Information Sciences* 501, 2019). Official source: `https://github.com/nkicsl/DDR-dataset`. We used the segmentation copy on Kaggle, `sunfish141/ddr-segmentation`. DDR images are not included in this submission.

## 2. Data Size & Format
- **Total Samples:** 81 high-resolution color retinal fundus photographs (`.jpg`, original resolution $4288 \times 2848$, 50° FOV captured with a Kowa VX-10 alpha fundus camera).
- **Official Split:**
  - **Training Set:** 54 fundus images
  - **Testing Set:** 27 fundus images
- **Ground-Truth Annotations:** Separate pixel-level binary masks (`.tif`) per lesion category, stacked into a 4-channel multi-label tensor `(4, H, W)` following WFDENet's exact class order:
  1. `EX` — Hard Exudates
  2. `HE` — Haemorrhages
  3. `SE` — Soft Exudates (Cotton-Wool Spots)
  4. `MA` — Microaneurysms (extremely small, 3–10 px lesions causing severe pixel-level class imbalance)

- **DDR:** official split of 383 training, 149 validation and 225 test images with the same four lesion masks. We use the 225 test images, resized to `1024 × 1024`, to test models trained on IDRiD. We also trained two models on the 383 DDR training images and chose the saved model with the 149 validation images (`ddr_experiments.py`, results in `results_ddr/`).

## 3. Preprocessing Steps
- **Spatial Resizing:** Images resized with bilinear interpolation and binary lesion masks with nearest-neighbor interpolation to the official WFDENet size `960 × 1440` (H × W, IDRiD's `2:3` aspect ratio). All reported checkpoints and tables (`results_fullres/`, `results_v2/`) were trained on `512×512` (v1) / `768×768` (v2) lesion-biased crops of the `960 × 1440` images and evaluated on whole `960 × 1440` images, with stress degradations applied in memory to the full-resolution image. *Note:* the materialised `stress_test_split/` is stored at `640 × 960` JPEG (quality 95) to keep the submission small, so re-scoring those files gives slightly lower absolute numbers than the tables; use the raw IDRiD download for exact reproduction.
- **Normalization:** Per-channel standardization using official WFDENet fundus statistics (`mean = [116.513, 56.437, 16.309]`, `std = [80.206, 41.232, 13.293]` in RGB).
- **Proposed Illumination-Invariant Enhancement (WFDENet-Plus only):** Contrast Limited Adaptive Histogram Equalization (**CLAHE**, `clipLimit=2.0`, `tileGridSize=8×8`) applied to the $L$-channel in CIE-LAB color space strictly within the circular retinal Field-of-View (`gray > 10`) to normalize uneven illumination without amplifying dark background border noise.

## 4. Curated Failure-Case / Stress-Test Subsets (`src/data/stress_test.py`)
To systematically expose baseline WFDENet failure modes across realistic clinical deployment conditions, we evaluate both models on the clean test set plus 5 deterministic stress-test scenarios applied to all 27 test images:

| Scenario | Formulation | Clinical / Real-World Motivation | Expected Baseline Vulnerability |
| :--- | :--- | :--- | :--- |
| `clean` | Unmodified IDRiD test set | Standard controlled screening clinic | Small `MA` lesion recall bottleneck |
| `low_illumination` | Gamma darkening ($\gamma = 2.2$) + radial vignetting ($0.55$) | Poor pupil dilation / underexposed fundus camera | Collapses Haar high-frequency amplitudes ($LH, HL, HH$) |
| `gaussian_noise` | Additive zero-mean Gaussian noise ($\sigma = 20$) | High-ISO low-cost camera sensor noise | Amplified by baseline `CCFAM` complex spectral attention |
| `defocus_blur` | Gaussian optical blur ($k = 9, \sigma = 2.5$) | Cataract, vitreous haze, or camera misfocus | Erases high-frequency edges of `MA` and `EX` |
| `low_resolution` | $4\times$ downsampling (`INTER_AREA`) + bicubic upsampling | Handheld / mobile tele-ophthalmology cameras | Severe loss of tiny `MA` dots and thin `HE` borders |
| `combined_hard` | Gamma $1.7$ + vignetting $0.35$ + blur ($k=5, \sigma=1.2$) + noise ($\sigma=12$) | Harsh real-world rural screening environment | Compound degradation across both `LFB` and `HFB` |

### 4b. Held-out corruptions (evaluation only — never used in any training run)
Because the robust models are trained with the *same families* of degradation as the five stress tests above (and the v2 augmentation ranges reach exactly the test severities γ=2.2 / σ=20), we additionally evaluate on corruptions that no model saw during training (`robustness_eval.py`):

| Scenario | Formulation | Motivation |
| :--- | :--- | :--- |
| `jpeg_q10` | JPEG re-encoding at quality 10 | Tele-ophthalmology upload compression |
| `motion_blur` | 15-px linear kernel at 45° | Patient eye / camera motion |
| `haze` | 45 % low-frequency veil (Gaussian σ=40) + lift, inside FOV | Cataract / media opacity scattering |
| `side_illumination` | Horizontal brightness ramp 0.35→1.1 + γ=1.2 | Off-axis flash, small pupil |
| `color_cast` | Channel gains R×0.80, G×1.10, B×1.30 | Camera vendor white-balance shift |
| `impulse_noise` | 2 % salt-and-pepper pixels | Transmission / sensor defects |
| `*_s35`, `*_g3`, `*_s4` | Gaussian noise σ=35, γ=3.0 + vignette 0.6, blur σ=4 | Seen families beyond every training range |

## 5. Targeted Augmentation (WFDENet-Plus Training)
- **Standard Geometric Augmentations (all variants, Colab full-res scripts):** Random horizontal/vertical flips, random 90° rotations, random affine rotation ($\pm 25^\circ$) and scaling ($0.85\times$–$1.15\times$) with probability 0.5, and mild brightness/contrast jitter. (The modular `train.py` uses a lighter $\pm 20^\circ$ / $0.9$–$1.1\times$ variant.)
- **Robustness-Aware Degradation Augmentation (RobAug, $p=0.35$ per crop):** One of gamma/vignetting ($\gamma \in [1.3, 2.1]$, v2: $[1.3, 2.2]$), Gaussian noise ($\sigma \in [6, 18]$, v2: $[6, 20]$), Gaussian blur ($k \in \{3,5,7\}$, $\sigma \in [0.8, 2.0]$, v2: up to 2.2) or down/up-sampling (scale $[0.3, 0.6]$, v2: $[0.28, 0.6]$). Used by `baseline_robaug` (control), `ablation_clahe`, `improved_full` and `wfdenet_plus_v2`; **not** used by `baseline` or `baseline_v2`.

## 6. Ethical & Legal Considerations
- IDRiD is a fully de-identified, publicly released research dataset distributed under Creative Commons Attribution 4.0 (CC BY 4.0) with institutional ethical approval obtained by the original dataset creators (Porwal et al., Eye Clinic, Nanded, India).
- DDR is released by its authors under CC BY-NC-SA 4.0 (non-commercial use, with attribution). We used it only for this course project and do not redistribute it.
- All code and models in this project are strictly for academic research and educational evaluation, not for clinical diagnosis without regulatory validation.
