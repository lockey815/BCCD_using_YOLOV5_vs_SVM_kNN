# BCCD Blood Cell Characterization 🩸

A Jupyter notebook that classifies blood cells from the **BCCD (Blood Cell Count and Detection)** dataset using two approaches: classical machine learning (kNN, SVM on hand-crafted features) and, as a second approach described in the notebook, deep learning with YOLOv5 on the original images.

## Overview

The notebook works on microscope images of blood smears and distinguishes three cell types:

- **RBC** — Red Blood Cells
- **WBC** — White Blood Cells
- **Platelets**

Total labeled cells: **4,886** across **364 images** (train 205, validation 87, test 72).

The dataset is **class-imbalanced** (RBCs dominate), which is why per-class precision and recall are reported, not just overall accuracy.

## Dataset

- **Name:** BCCD (Blood Cell Count and Detection)
- **Source:** Kaggle — `orvile/bccd-blood-cell-count-and-detection-dataset`
- **Format:** images + JSON annotations (Supervisely-style), one JSON per image with `objects`, each having a `classTitle` (label) and `points.exterior` (bounding box)
- **Downloaded via:** `kagglehub.dataset_download(...)`

## Requirements

- Python 3 with Jupyter
- `kagglehub`, `opencv-python` (`cv2`), `numpy`, `pandas`, `matplotlib`, `scikit-image` (`skimage`), `scikit-learn`

The notebook assumes a Kaggle-style path:

```python
BASE = "/kaggle/input/datasets/orvile/bccd-blood-cell-count-and-detection-dataset"
SPLITS = ["train", "val", "test"]
