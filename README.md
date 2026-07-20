# A Comparative Study of ML, DL, and Ensemble Models for Automated Mineral Classification in Thin-Section Microscopy Images

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15%2B-orange.svg)](https://www.tensorflow.org/)

Source code accompanying the manuscript:

> **Amer, B.G., Mousa, H.M., Dawoud, M., Youssef, A.** *A Comparative Study of Machine Learning, Deep Learning, and Ensemble Models for Automated Mineral Classification in Thin-Section Microscopy Images.* Submitted to *Computers & Geosciences*, 2026.

This repository contains the complete pipeline used to (i) augment an imbalanced 95-image thin-section mineral dataset into 400 class-balanced images, (ii) train and evaluate **15 machine-learning, deep-learning, and ensemble models**, and (iii) reproduce every number reported in the paper's Tables 4–6.

---

## Table of Contents

1. [Overview](#overview)
2. [Repository structure](#repository-structure)
3. [Requirements](#requirements)
4. [Installation](#installation)
5. [Dataset](#dataset)
6. [How to run](#how-to-run)
7. [Reproducing the paper's results](#reproducing-the-papers-results)
8. [Models evaluated](#models-evaluated)
9. [Key results](#key-results)
10. [Citation](#citation)
11. [License](#license)
12. [Contact](#contact)

---

## Overview

Automated mineral classification from thin-section microscopy images is limited by data scarcity and by a common assumption that data augmentation universally improves model performance. This project systematically tests that assumption by benchmarking **15 models across three families** — traditional machine learning, deep learning, and ensembles — **before and after** applying a geometric-and-photometric augmentation pipeline to the *Italy Thin Section Dataset*.

Main finding: augmentation effects are **strongly architecture-dependent**. Multi-scale networks (InceptionV3) gained +19.54 percentage points of accuracy, while pixel-statistical models (Naive Bayes) lost 39.21 percentage points.

All experiments run on the **free tier of Google Colab (NVIDIA T4 GPU, 5-hour session)** — no dedicated hardware required.

---

## Repository structure

```
A_Comparative_Study_of_ML_DL_EL-Models/
├── A_Comparative_Study_of_ML_DL_EL-Models_Augmented_Italy_Igneous_dataset.ipynb
│       # Main Jupyter notebook: augmentation + all 15 models + evaluation
├── README.md                # This file
├── LICENSE                  # MIT License
└── .gitignore
```

---

## Requirements

- **Python** 3.11 (developed and tested on Google Colab)
- **GPU** with ≥ 12 GB VRAM recommended (e.g., NVIDIA T4). CPU-only execution is possible but slow.

### Python packages

| Package | Minimum version |
|---|---|
| tensorflow | 2.15 |
| scikit-learn | 1.3 |
| albumentations | 1.3 |
| opencv-python | 4.8 |
| numpy | 1.24 |
| pandas | 2.0 |
| matplotlib | 3.7 |
| seaborn | 0.12 |
| ipython-autotime | 0.3 |

---

## Installation

### Option 1 — Google Colab (recommended, matches the paper)

1. Open the notebook directly in Colab:
   [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MscModelTrain/A_Comparative_Study_of_ML_DL_EL-Models/blob/main/A_Comparative_Study_of_ML_DL_EL-Models_Augmented_Italy_Igneous_dataset.ipynb)
2. In Colab, go to `Runtime → Change runtime type → GPU (T4)`.
3. All dependencies install automatically from the first notebook cells.

### Option 2 — Local install

```bash
# Clone
git clone https://github.com/MscModelTrain/A_Comparative_Study_of_ML_DL_EL-Models.git
cd A_Comparative_Study_of_ML_DL_EL-Models

# Create an isolated environment
python3.11 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# Install dependencies
pip install --upgrade pip
pip install tensorflow>=2.15 scikit-learn>=1.3 albumentations>=1.3 \
            opencv-python numpy pandas matplotlib seaborn ipython-autotime jupyter

# Launch Jupyter
jupyter notebook
```

---

## Dataset

The study uses the **Italy Thin Section Dataset**, comprising 95 thin-section images across four rock-forming minerals:

| Class | Original images | After augmentation |
|---|---|---|
| Augite | 12 | 100 |
| Biotite | 35 | 100 |
| Olivine | 23 | 100 |
| Plagioclase | 25 | 100 |
| **Total** | **95** | **400** |

Expected folder layout before running:

```
dataset/
├── Augite/
├── Biotite/
├── Olivine/
└── Plagioclase/
```

The augmentation cell in the notebook creates a parallel `dataset_augmented/` directory with the same layout.

---

## How to run

1. Place the raw dataset under `dataset/` following the layout above (or mount your Google Drive and update `DATASET_PATH`).
2. Open the notebook `A_Comparative_Study_of_ML_DL_EL-Models_Augmented_Italy_Igneous_dataset.ipynb`.
3. Execute cells top-to-bottom. The notebook is organized into the following blocks:

   1. **General** — installs dependencies and enables autotime.
   2. **Data augmentation** — applies the Albumentations pipeline (HorizontalFlip, VerticalFlip, RandomRotate90, RandomBrightnessContrast, GaussianBlur, ElasticTransform, ShiftScaleRotate) until each class contains 100 images.
   3. **Preprocessing** — resizes images to 275×183×3, label-encodes classes, normalizes pixels to [0, 1], and applies a stratified 80/20 split (`random_state = 42`).
   4. **Traditional ML** — Logistic Regression, SVM, KNN, Naive Bayes, Decision Tree, MLP.
   5. **Deep learning** — Simple CNN, VGG16, ResNet50, InceptionV3 (Adam, categorical cross-entropy, 10 epochs, batch size 8; ImageNet backbones frozen).
   6. **Ensembles** — Random Forest, Gradient Boosting, AdaBoost, Bagging, soft-voting Voting Classifier (LR + RF + SVM).
   7. **Evaluation** — accuracy, macro-averaged precision, recall, F1-score, plus wall-clock training and inference times.

---

## Reproducing the paper's results

The random seed is fixed to `random_state = 42` throughout, so a full end-to-end run of the notebook reproduces Tables 4, 5, and 6 of the manuscript (up to non-deterministic GPU kernels).

Expected wall-clock time on a Colab T4 GPU: **≈ 3.5–4 hours** for the full pipeline (dominated by Gradient Boosting and the Voting Classifier on the augmented dataset).

---

## Models evaluated

**Traditional machine learning (6):** Logistic Regression, Support Vector Machine, K-Nearest Neighbors, Gaussian Naive Bayes, Decision Tree, Multi-Layer Perceptron.

**Deep learning (4):** Simple CNN (single Conv2D block), VGG16, ResNet50, InceptionV3 (last three with ImageNet-pretrained backbones frozen).

**Ensembles (5):** Random Forest, Gradient Boosting, AdaBoost, Bagging, Voting Classifier (soft voting of LR + RF + SVM).

---

## Key results

Post-augmentation top-line numbers (see the manuscript for full tables):

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **InceptionV3** | **93.75%** | 94.05% | 93.75% | **93.81%** |
| VGG16 | 80.00% | 80.91% | 80.00% | 79.15% |
| Voting Classifier | 70.00% | 73.81% | 70.00% | 70.45% |
| Simple CNN | 68.75% | 70.43% | 68.75% | 68.96% |
| Naive Bayes | 45.00% | 46.34% | 45.00% | 45.21% |

Δ vs. pre-augmentation: **InceptionV3 +19.54 pp** ; **Naive Bayes −39.21 pp**.

---

## Citation

If you use this code or its findings, please cite:

```bibtex
@article{Amer2026CG,
  author  = {Amer, Badr G. and Mousa, Hamdy M. and Dawoud, Maher and Youssef, Anas},
  title   = {A Comparative Study of Machine Learning, Deep Learning, and Ensemble Models
             for Automated Mineral Classification in Thin-Section Microscopy Images},
  journal = {Computers \& Geosciences},
  year    = {2026},
  note    = {Submitted}
}
```

Related prior work by the same authors:

- Amer, B.G., Mousa, H.M., Dawoud, M., Youssef, A., 2025. *A photomicrographic dataset of rocks for the accurate classification of minerals.* **Scientific Data** 12 (1), 1775.
- Amer, B.G., Mousa, H.M., Dawoud, M., Youssef, A., 2026. *A performance evaluation of microscopic geological datasets for mineral classification using machine and deep learning techniques.* **International Journal of Computers and Information** 13 (2), 1–20.

---

## License

Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for details.

---

## Contact

**Badr G. Amer** (corresponding author)
Faculty of Computers and Artificial Intelligence, Matrouh University, Matrouh, Egypt
📧 badrgamal@mau.edu.eg
🔗 GitHub: [MscModelTrain](https://github.com/MscModelTrain)

---

*This work was supported by The Science, Technology & Innovation Funding Authority (STDF) and The Egyptian Knowledge Bank (EKB) for open-access funding.*
