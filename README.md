
# Machine Learning Projects: Banana Disease Detection & Blood Cell Characterization 🍌🩸

A collection of two independent machine learning projects focused on image classification, computer vision, and intelligent image analysis.

The repository contains two self-contained Jupyter notebooks demonstrating different approaches to machine learning:

1. **Banana Disease Detection** – Deep learning using transfer learning with MobileNetV3-Small.
2. **Blood Cell Characterization** – Classical machine learning using hand-crafted image features, k-Nearest Neighbours (kNN), and Support Vector Machines (SVM).

Each notebook can be executed independently.

---

## 📂 Repository Structure

```text
Machine-Learning-Projects/
│
├── banana_detector_gpu.ipynb
├── bccd-characterization-model-c (4).ipynb
└── README.md
```

---

# 🍌 Project 1: Banana Disease Detection

## Overview

The Banana Disease Detector is a deep-learning application designed to classify banana leaf images into three categories:

- **Healthy**
- **Black Sigatoka**
- **Fusarium Wilt**

The project uses transfer learning to develop an image classifier capable of recognizing visual symptoms associated with these banana leaf conditions.

The complete workflow is implemented in a Jupyter notebook, including dataset acquisition, preprocessing, model training, evaluation, prediction, and ONNX model export.

## Dataset

The project uses banana leaf images from Tanzania, obtained through Zenodo.

Three image classes are considered:

| Class | Description |
|---|---|
| Healthy | Banana leaves without visible disease symptoms |
| Black Sigatoka | Banana leaves affected by Black Sigatoka |
| Fusarium Wilt | Banana leaves showing symptoms associated with Fusarium wilt |

### Dataset Preparation

The notebook:

- Downloads the dataset from Zenodo.
- Samples up to 600 images per class.
- Resizes images to 224 × 224 pixels.
- Splits the dataset into training, validation, and testing sets.

| Dataset Split | Percentage |
|---|---:|
| Training | 70% |
| Validation | 15% |
| Testing | 15% |

Images are ordered by filename number before splitting to help reduce leakage between closely related images.

## Model Architecture

The project uses **MobileNetV3-Small**, a lightweight convolutional neural network available in PyTorch Torchvision.

The pretrained classification head is replaced with a custom output layer containing three neurons corresponding to the three banana leaf classes.

### Training Strategy

Training takes place in two stages:

**Stage 1: Feature Extraction**

- Freeze the pretrained feature-extraction layers.
- Train the new classification head.
- Epochs: 10.
- Learning rate: 0.001.

**Stage 2: Fine-Tuning**

- Unfreeze the complete network.
- Fine-tune the model using a smaller learning rate.
- Epochs: 15.
- Learning rate: 0.0001.

### Training Techniques

- Transfer learning.
- Early stopping with patience of 4 epochs.
- Best-weight restoration based on validation loss.
- Data augmentation.
- ImageNet normalization.
- Frozen Batch Normalization statistics during the first training stage.

### Data Augmentation

The following transformations are applied during training:

- Horizontal flipping.
- Vertical flipping.
- Random rotation (±20°).
- Color jitter.

## Configuration

The main training parameters are:

```python
SIZE, BATCH = 224, 32
PER_CLASS = 600
WORKERS = 0 if os.name == "nt" else 4
```

These parameters can be adjusted depending on available hardware and memory.

## Prediction and Decision Support

The notebook implements a `diagnose(path)` function.

It allows users to provide a banana leaf image and obtain:

- Predicted disease class.
- Prediction confidence.
- Corresponding decision-support guidance.

Predictions should be interpreted as experimental model outputs rather than confirmed agricultural diagnoses.

## ONNX Export

The trained model can be exported into ONNX format for deployment and offline inference.

The notebook generates:

| File | Description |
|---|---|
| `banana.onnx` | Exported MobileNetV3-Small model |
| `banana_labels.txt` | Class-label mapping |

ONNX Runtime is used to verify the exported model's offline inference performance.

---

# 🩸 Project 2: BCCD Blood Cell Characterization

## Overview

The Blood Cell Characterization project explores the application of machine learning and computer vision to blood-cell image classification.

The notebook focuses on distinguishing three major blood-cell categories:

- **Red Blood Cells (RBC)**
- **White Blood Cells (WBC)**
- **Platelets**

It demonstrates a classical machine-learning pipeline involving image preprocessing, hand-crafted feature extraction, and classification.

The notebook also discusses YOLOv5 as an object-detection approach for blood-cell analysis.

## Dataset

The project uses the **Blood Cell Count and Detection (BCCD)** dataset obtained through Kaggle.

The dataset contains images representing different blood-cell categories.

| Cell Type | Description |
|---|---|
| RBC | Red Blood Cells |
| WBC | White Blood Cells |
| Platelets | Small blood components involved in clotting |

## Machine Learning Approach

The notebook implements a classical machine-learning workflow:

1. Dataset loading.
2. Image preprocessing.
3. Hand-crafted feature extraction.
4. Feature preparation.
5. Model training.
6. Classification and evaluation.

### Classification Algorithms

**1. k-Nearest Neighbours (kNN)**

A supervised learning algorithm that classifies samples based on the classes of their nearest neighbours in feature space.

**2. Support Vector Machine (SVM)**

A supervised learning algorithm that learns decision boundaries to distinguish between different blood-cell categories.

### YOLOv5

YOLOv5 is also discussed in the context of blood-cell detection.

Unlike image classification, object detection identifies and localizes objects within an image using bounding boxes and predicted class labels.

## Evaluation

The notebook explores the performance of the implemented classification methods.

Relevant evaluation measures include:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Confusion matrix.

Refer to the notebook for the actual experimental results.

---

# ⚙️ Technologies and Libraries

| Technology | Application |
|---|---|
| Python | Main programming language |
| Jupyter Notebook | Development environment |
| PyTorch | Deep-learning framework |
| Torchvision | Pretrained computer-vision models |
| MobileNetV3-Small | Banana disease classification |
| NumPy | Numerical computation |
| Matplotlib | Data visualization |
| Pillow | Image processing |
| Scikit-learn | Classical machine learning and evaluation |
| ONNX | Model interoperability and deployment |
| ONNX Runtime | Offline model inference |
| YOLOv5 | Object-detection approach discussed in the BCCD project |

---

# 🚀 Installation and Getting Started

## Requirements

- Python 3.x
- Jupyter Notebook or JupyterLab
- Internet connection for dataset acquisition.
- GPU recommended for banana disease model training.
- Approximately 15 GB of free disk space for the banana dataset workflow.

## 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
```

Navigate into the project directory:

```bash
cd YOUR_REPOSITORY
```

## 2. Install PyTorch

Install the PyTorch version compatible with your operating system and GPU configuration.

Official installation guide:

https://pytorch.org/get-started/locally/

## 3. Install Jupyter

```bash
pip install notebook jupyterlab
```

## 4. Launch Jupyter

```bash
jupyter notebook
```

Open either notebook and execute its cells according to its instructions.

---

# 📓 Running the Notebooks

### Banana Disease Detection

Open:

`banana_detector_gpu.ipynb`

Execution procedure:

1. Run the dependency installation cell.
2. Restart the kernel.
3. Execute the notebook cells in order.
4. Allow the dataset to download.
5. Train and evaluate the classifier.
6. Test the `diagnose(path)` function.
7. Export and verify the ONNX model.

### Blood Cell Characterization

Open:

`bccd-characterization-model-c (4).ipynb`

Execution procedure:

1. Open the notebook.
2. Configure dataset access as required.
3. Execute the preprocessing and feature-extraction cells.
4. Train the kNN and SVM classifiers.
5. Review the evaluation results.

Check each notebook for its specific dependencies and dataset setup.

---

# ⚠️ Limitations and Responsible Use

These projects are intended for educational, research, and experimental purposes.

**Banana Disease Detection**
- Classification performance depends on dataset quality and image conditions.
- Images captured under different lighting and environmental conditions may affect predictions.
- Model predictions should be verified by qualified agricultural specialists.

**Blood Cell Characterization**
- The model is an experimental image-classification system.
- Performance depends on image quality, feature extraction, and dataset characteristics.
- It is not a clinically validated diagnostic system.
- Predictions must not be used independently to make patient-care decisions.

---

# 🔬 Future Improvements

Potential extensions include:

- Expanding the banana disease dataset with additional disease classes.
- Comparing MobileNetV3 with EfficientNet and ResNet architectures.
- Hyperparameter optimization.
- Model quantization for edge deployment.
- Developing a web-based prediction interface.
- Exploring deep-learning approaches for blood-cell classification.
- Implementing YOLO-based blood-cell detection and localization.
- Integrating explainable AI techniques such as Grad-CAM.

---

# 👨‍💻 Author

**Lofoga Innocent**

Biomedical Engineering | Machine Learning | Medical Imaging | Computer Vision

GitHub: [@lockey815](https://github.com/lockey815)

---

# 📜 License and Attribution

Check the original dataset licenses and usage conditions before redistributing datasets or derived materials.

A repository license should be added to specify permissions for using, modifying, and distributing the project code.

---

**If you find these projects useful, consider giving the repository a ⭐ on GitHub!**
