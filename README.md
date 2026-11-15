<div align="center">

<h1>Edge-Perception Deformable YOLO for<br>
Real-Time, Explainable Wind Turbine Blade Defect Detection</h1>

<p><strong>Edge-aware • Deformable • Explainable • Real-time</strong></p>

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO-111F68?style=for-the-badge)](https://github.com/ultralytics/ultralytics)
[![Primary mAP@50](https://img.shields.io/badge/Primary%20mAP%4050-95.7%25-2ea44f?style=for-the-badge)](#results)
[![Real-time](https://img.shields.io/badge/Inference-~1000%20FPS-00a98f?style=for-the-badge)](#results)
[![License](https://img.shields.io/badge/License-MIT-228B22?style=for-the-badge)](pyproject.toml)

**A lightweight and explainable YOLO framework for UAV-based wind turbine blade inspection.**

</div>

<div align="center">

EPD-YOLO combines edge-aware feature learning, deformable convolution, coordinate
attention, and Grad-CAM explainability in a compact end-to-end detector.

<br><br>

<table>
  <tr>
    <td><strong>95.7%</strong><br>Primary mAP@50</td>
    <td><strong>~1.0 ms</strong><br>Detection latency</td>
    <td><strong>5 + 2</strong><br>Defect classes</td>
    <td><strong>~1000 FPS</strong><br>Detection-only speed</td>
  </tr>
</table>

</div>

> **Paper:** *Edge-Perception Deformable YOLO for Real-Time, Explainable Wind
> Turbine Blade Defect Detection*  
> **Status:** IEEE Access manuscript

## Overview

Wind turbine blade defects are often small, low-contrast, irregular, and difficult
to localize reliably after repeated feature-map downsampling. EPD-YOLO addresses
these challenges through four complementary components:

- **MEPE (Multi-scale Edge Perception Enhancement):** preserves fine edge
  information at the P3 feature scale for cracks, holes, and other small defects.
- **C3k2-DCNv2-MPCA blocks:** combine modulated deformable convolution with
  coordinate attention at the P4 and P5 backbone stages.
- **EG-Neck (Edge-Guided Feature Pyramid Neck):** injects MEPE features into the
  top-down feature pathway through learnable residual fusion.
- **Grad-CAM explainability:** produces class-discriminative saliency maps for
  visual verification of model decisions.

On the primary five-class benchmark, the reported model reaches **95.7% mAP@50**,
with approximately **1.0 ms/image** detection-only latency on an NVIDIA RTX 4090.
Grad-CAM is an optional post-processing step and adds approximately 3–5 ms/image.

## Table of Contents

- [Overview](#overview)
- [Dataset Information](#dataset-information)
- [Code Information](#code-information)
- [Repository Structure](#repository-structure)
- [Overall Architecture Diagram](#overall-architecture-diagram)
- [Training Configuration](#training-configuration)
- [Installation & Environment Setup](#installation--environment-setup)
- [Usage](#usage)
- [Output](#output)
- [Results](#results)
- [Citation](#citation)
- [Authors](#authors)

## Dataset Information

### Primary dataset: five-class blade defects

The primary dataset is the publicly available [Wind Turbine Blade Surface Defect
Dataset](https://github.com/zhaowenhai2023/Wind-turbine-blade-surface-defect-dataset).
The original `ff` (fiber failure) class was removed because it had no training
instances. The curated dataset contains **3,808 images and annotations**:

| Split | Images | Classes |
|---|---:|---|
| Train | 3,046 | Blade, Corrosion, Crack, Hole, Spalling |
| Test | 762 | Blade, Corrosion, Crack, Hole, Spalling |
| **Total** | **3,808** | **5** |

Prepare the five-class version from the original dataset:

```bash
python scripts/prepare_primary_dataset.py \
    --src-yaml /path/to/raw/data.yaml \
    --remove ff
```

Update `path` in [`configs/data/primary_5cls.yaml`](configs/data/primary_5cls.yaml)
to point to the generated dataset.

### Cross-dataset: Kaggle two-class dataset

The independent [YOLO Annotated Wind Turbines
(586x371)](https://www.kaggle.com/datasets/ajifoster3/yolo-annotated-wind-turbines-586x371/data)
dataset contains **2,995 images** with two classes: `dirt` and `damage`.

| Split | Images | Classes |
|---|---:|---|
| Train | 2,395 | Dirt, Damage |
| Validation | 600 | Dirt, Damage |
| **Total** | **2,995** | **2** |

Update `path` in [`configs/data/kaggle_2cls.yaml`](configs/data/kaggle_2cls.yaml)
after downloading and extracting the dataset.

## Code Information

The codebase is a modular Python package built on Ultralytics YOLO. It provides:

- dataset preparation and class filtering;
- EPD-YOLO and baseline training;
- validation and per-class metric export;
- image inference and prediction visualization;
- MEPE edge-response visualization;
- optional Grad-CAM saliency generation.

The model configuration is defined in
[`configs/model/epd_yolo26n.yaml`](configs/model/epd_yolo26n.yaml). The package
implementation is under [`src/epd_yolo/`](src/epd_yolo/).

## Repository Structure

```text
EPD-YOLO/
├── configs/
│   ├── data/
│   │   ├── primary_5cls.yaml       # five-class primary dataset
│   │   └── kaggle_2cls.yaml        # two-class cross-dataset
│   ├── model/
│   │   └── epd_yolo26n.yaml        # EPD-YOLO architecture
│   └── baselines.yaml               # YOLO baseline configurations
├── Figures/                         # architecture, metrics, and XAI figures
├── scripts/
│   ├── prepare_primary_dataset.py
│   └── reference_ablation_table.py
├── src/epd_yolo/
│   ├── data/                        # dataset preparation utilities
│   ├── modules/                     # DCNv2, MPCA, MEPE, and registration
│   ├── train.py                     # training entry point
│   ├── evaluate.py                  # evaluation entry point
│   ├── predict.py                   # inference entry point
│   ├── visualize.py                 # MEPE visualization
│   └── gradcam.py                   # Grad-CAM visualization
├── requirements.txt
├── pyproject.toml
└── README.md
```

## Overall Architecture Diagram

![EPD-YOLO overall architecture](Figures/fig_archiecture.png)

*Figure: EPD-YOLO extends the YOLO26n foundation with MEPE edge preservation,
C3k2-DCNv2-MPCA backbone blocks, EG-Neck feature fusion, and an NMS-free
three-scale detection head.*

The architecture uses a YOLO26n foundation, MEPE at the P3 scale,
C3k2-DCNv2-MPCA blocks at P4/P5, an edge-guided neck, and a three-scale
NMS-free detection head.

## Training Configuration

The paper reports the following configuration for the primary experiments:

| Hyperparameter | Value |
|---|---|
| Epochs | 100 |
| Image size | 640 × 640 |
| Batch size | 16 |
| Optimizer | SGD, momentum 0.937 |
| Initial learning rate | 0.01 |
| Final learning rate | 0.0001, cosine decay |
| Weight decay | 0.0005 |
| Warmup | 3 epochs |
| Mosaic augmentation | Enabled |
| Training IoU threshold | 0.70 |
| Inference confidence threshold | 0.25 |
| Framework | Ultralytics 8.4.x, PyTorch 2.x |
| Reference device | NVIDIA RTX 4090 |

The repository also includes recorded training presets in
[`src/epd_yolo/hyperparams.py`](src/epd_yolo/hyperparams.py). Use the preset that
matches the experiment you want to reproduce.

## Installation & Environment Setup

Create an isolated environment and install the package:

```bash
python -m venv .venv

# Linux/macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
pip install -e .
```

Training DCNv2 at full speed requires a CUDA-enabled PyTorch and a GPU with
`torchvision.ops.deform_conv2d`. A CPU fallback is available for smoke tests,
but it is not intended for production training.

## Usage

### Train EPD-YOLO

```bash
python -m epd_yolo.train \
    --model epd_yolo26n \
    --data configs/data/primary_5cls.yaml \
    --hp novel \
    --epochs 100 \
    --batch 16 \
    --device 0 \
    --project runs/epd_yolo26n \
    --name primary
```

### Evaluate a checkpoint

```bash
python -m epd_yolo.evaluate \
    --weights runs/epd_yolo26n/primary/weights/best.pt \
    --data configs/data/primary_5cls.yaml \
    --split test \
    --out results/epd_yolo26n_primary_test
```

The evaluator reports precision, recall, mAP@50, and mAP@50–95 by class and
writes CSV and LaTeX table outputs.

### Run inference

```bash
python -m epd_yolo.predict \
    --weights runs/epd_yolo26n/primary/weights/best.pt \
    --source /path/to/test/images \
    --n 6 \
    --out predictions.png
```

### Generate explainability outputs

```bash
# MEPE edge-response visualization
python -m epd_yolo.visualize \
    --image sample.jpg \
    --out mepe_edge.png

# Grad-CAM saliency visualization
python -m epd_yolo.gradcam \
    --weights runs/epd_yolo26n/primary/weights/best.pt \
    --image sample.jpg \
    --layer 15 \
    --out gradcam.png
```

## Output

Typical outputs include:

- trained weights: `runs/<experiment>/weights/best.pt`;
- validation metrics: CSV and LaTeX tables under the selected output directory;
- detection images: annotated bounding-box predictions;
- MEPE edge maps: intermediate edge-response visualizations;
- Grad-CAM maps: class-discriminative saliency overlays.

Generated experiment folders are intentionally not included in this repository.

## Results

### Primary five-class test set

Results below are single-run point estimates reported in the paper.

| Model | Precision (%) | Recall (%) | mAP@50 (%) | mAP@50–95 (%) | Params (M) | GFLOPs |
|---|---:|---:|---:|---:|---:|---:|
| YOLOv5n | 88.0 | 82.9 | 87.7 | 66.4 | 2.5 | 7.1 |
| YOLOv8n | 92.3 | 88.6 | 93.3 | 72.9 | 3.0 | 8.1 |
| YOLOv10n | 90.5 | 89.5 | 91.9 | 74.6 | 2.3 | 6.6 |
| YOLO11n | 91.9 | 88.2 | 91.7 | 72.5 | 2.6 | 6.4 |
| YOLO12n | 90.1 | 87.7 | 91.8 | 72.9 | 2.6 | 7.3 |
| YOLO26n | 94.9 | 85.8 | 91.2 | 70.4 | 2.4 | 5.3 |
| **EPD-YOLO** | **95.5** | **93.2** | **95.7** | **84.3** | **2.5** | **5.3** |

### Cross-dataset evaluation

On the Kaggle two-class dataset, EPD-YOLO leads in precision and mAP@50 but
does not lead in recall or mAP@50–95:

| Model | Precision (%) | Recall (%) | mAP@50 (%) | mAP@50–95 (%) |
|---|---:|---:|---:|---:|
| YOLO26n | 83.8 | **78.7** | 82.9 | **59.1** |
| **EPD-YOLO** | **86.9** | 78.1 | **83.0** | 56.2 |

Detection-only inference is reported at approximately **1,000 FPS** on an RTX
4090. Enabling Grad-CAM reduces the combined pipeline to approximately
**167–250 FPS**. These measurements and accuracy values are single-run results;
multi-seed confidence intervals were not reported.

## Citation

If you use this repository or EPD-YOLO in your research, please cite:

```bibtex
@article{mia2026epdyolo,
  author  = {Mia, Md. Uzzal and Arafat, Yasir and Basak, Avishek and
             Debnath, Sajib and Hosain, Md. Sarwar and Ohidujjaman and
             Shimamura, Tetsuya},
  title   = {Edge-Perception Deformable YOLO for Real-Time, Explainable
             Wind Turbine Blade Defect Detection},
  journal = {IEEE Access},
  year    = {2026},
  note    = {Manuscript under review}
}
```

## Authors

- **Md. Uzzal Mia** — Pabna University of Science and Technology, Bangladesh
- **Yasir Arafat** — Pabna University of Science and Technology, Bangladesh
- **Avishek Basak** — Pabna University of Science and Technology, Bangladesh
- **Sajib Debnath** — O&M Analytics, AES Clean Energy, USA
- **Md. Sarwar Hosain** — Pabna University of Science and Technology, Bangladesh
- **Ohidujjaman** — United International University, Bangladesh
- **Tetsuya Shimamura** — Saitama University, Japan

For questions about the research, contact **Md. Sarwar Hosain** at
`sarwar.ice@pust.ac.bd`.

## License

This project is distributed under the MIT license declared in
[`pyproject.toml`](pyproject.toml). Please verify that the license matches your
institutional and publication requirements before redistribution.
