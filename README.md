# Diabetic retinopathy segmentation on poor-quality eye photos

**Muhammad Ibrahim Ghauri and Okasha Yamin**
Computer Vision course project, Fall 2026, FAST-NUCES

[Report (PDF)](2_Report/Project_Report.pdf) · [Slides](3_Presentation/WFDENet_DR_Robustness_Presentation.pptx) · [Run the demo](#run)

## Abstract

Diabetic retinopathy is an eye disease that can lead to blindness. Models can mark its signs in photos of the retina, but they are usually tested on clean photos, while real clinics also take bad ones.

We rebuilt **WFDENet** (Li, Ma and Wu, *Pattern Recognition* 172, 2026) and tested it on photos with poor lighting, blur, low resolution and noise. On clean photos our copy reaches an average Dice score of 64.4%, against 68.1% in the paper. With sensor noise, the score falls to 12.2%.

Training the same network on damaged photos raised the score under noise to **45.8%**, with no significant loss on clean photos. We also added new modules to the network (WFDENet-Plus). When both networks were trained in the same way, the modules made no significant difference on clean photos or in our five main tests. Better training data helped much more than a more complex network.

![A noisy eye photo, the expert's marks, the baseline's result and the improved model's result](1_Code_Models_Dataset/results_fullres/visuals/gaussian_noise/IDRiD_55_compare.png)

*From left: a noisy photo, the expert's marks, the baseline, and WFDENet-Plus trained on damaged photos. The baseline marks bleeding (red) where there is none.*

## What the model finds

| Sign | What it looks like |
| :--- | :--- |
| Hard exudates (EX) | Bright yellow deposits |
| Haemorrhages (HE) | Dark red bleeding |
| Soft exudates (SE) | Pale, fluffy spots |
| Microaneurysms (MA) | Tiny red dots, the hardest to find |

This is a student research project, not a medical tool.

## What is in this repository

| Deliverable | Where |
| :--- | :--- |
| Report | `2_Report/Project_Report.pdf` |
| Slides | `3_Presentation/WFDENet_DR_Robustness_Presentation.pptx` |
| Code, trained models, dataset | `1_Code_Models_Dataset/` |
| Dataset description | `1_Code_Models_Dataset/docs/DATASET_DESCRIPTION.md` |
| Failure-case test images | `1_Code_Models_Dataset/stress_test_split/` |
| Longer training runs and the matched comparison | `V2_Option1_Option2_Upgraded/` |

Keep the folder names as they are: the scripts use them to find the trained models.

## Baseline and improved system

| | Code | Trained model |
| :--- | :--- | :--- |
| **Baseline** (the paper's network) | `src/baseline/wfdenet.py` | `checkpoints_fullres/baseline` |
| **Improvement 1:** training on degraded photos | `src/data/`, `colab/fullres_train_eval.py` | `checkpoints_fullres/baseline_robaug` |
| **Improvement 2:** new network modules (WFDENet-Plus) | `src/improved/wfdenet_plus.py` | `checkpoints_fullres/improved_full` |
| **Fair comparison:** both networks, same training | `V2_Option1_Option2_Upgraded/v3_matched_control_colab.py` | `V2_Option1_Option2_Upgraded/checkpoints_v3/` |

The same two networks, trained on the second dataset (DDR), are in `results_ddr/checkpoints_ddr/`.

The original authors' code is at https://github.com/xuanli01/WFDENet.

## Install

```bash
cd 1_Code_Models_Dataset
pip install -r requirements.txt
```

## Run

```bash
# Live demo: baseline and improved side by side. Choose "gaussian_noise" to see the baseline fail.
streamlit run demo/app.py

# Quick check on the included noisy images, no download needed (a few minutes on a CPU)
python robustness_eval.py --models baseline baseline_robaug --scenarios gaussian_noise --output_dir results_check
# Expected: baseline about 11.5, baseline_robaug about 44.4 (the included images are smaller than the originals)

# Full comparison on clean and damaged photos (downloads IDRiD, 584 MB)
python evaluate.py --data_dir data/idrid

# Rebuild the final tables and confidence intervals from the saved per-image results
python robustness_eval.py --aggregate_only --output_dir results_robustness_fullres

# Train
python train.py --variant baseline
python train.py --variant improved_full
```

`train.py` is a short version for a small GPU. The submitted models were trained with the scripts in the table above, on Colab and Kaggle GPUs. `ddr_experiments.py` runs the tests and the training on the second dataset, DDR.

## Results

Average Dice (%) on the 27 IDRiD test images at 960×1440:

| Test photos | Baseline | Baseline, trained on degraded photos | Fair comparison: original network | Fair comparison: WFDENet-Plus |
| :--- | ---: | ---: | ---: | ---: |
| Clean | 64.4 | 64.2 | 65.1 | 65.2 |
| Dim light | 50.4 | 61.5 | 62.1 | 62.9 |
| Blur | 49.7 | 59.4 | 60.8 | 61.8 |
| Low resolution | 53.3 | 62.0 | 63.0 | 63.1 |
| Sensor noise | 12.2 | 45.8 | 47.7 | 49.1 |
| All combined | 12.9 | 46.9 | 45.4 | 48.0 |

- The big gain comes from training on degraded photos.
- The new modules make no significant difference when both networks are trained the same way (last two columns).
- Each model was trained once on a small dataset, so small differences could be chance. Confidence intervals are in `results_robustness_fullres/paired_bootstrap.csv`.
- In the first two columns, the saved model was chosen by its score on the clean test photos. The last two columns use a separate validation set.

Trained on DDR instead, average Dice (%):

| | Tested on DDR | Tested on IDRiD |
| :--- | ---: | ---: |
| Original network | 44.9 | 55.6 |
| WFDENet-Plus | 41.7 | 56.6 |

All DDR results are in `results_ddr/ddr_summary.csv`.

Example outputs for every condition, including the failure cases, are in `results_fullres/visuals/`. Each image shows the input, the expert's marks, the baseline and WFDENet-Plus.

## Sources and AI use

- Data: IDRiD (CC BY 4.0) and DDR (CC BY-NC-SA 4.0). DDR images are not included.
- An AI assistant was used to write parts of the training and evaluation code, to analyse the results, and to draft text in the report and slides.
