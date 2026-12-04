# Intel Image Classification (Custom CNN vs. ResNet34)

A PyTorch deep learning project for multi-class natural scene classification on the **Intel Image Classification** dataset across six categories: `buildings`, `forest`, `glacier`, `mountain`, `sea`, and `street`.

This repository compares a **Custom Convolutional Neural Network (Custom CNN)** trained from scratch against an ImageNet-pretrained **ResNet34** fine-tuned via a two-phase transfer learning pipeline.

---

## Table of Contents

1. [Project Overview and Objectives](#project-overview-and-objectives)
2. [Dataset Description and Folder Structure](#dataset-description-and-folder-structure)
3. [Preprocessing Techniques](#preprocessing-techniques)
4. [Model Architectures](#model-architectures)
5. [Training Configuration](#training-configuration)
6. [Evaluation Results and Model Comparison](#evaluation-results-and-model-comparison)
7. [Confusion Matrix and Error Analysis](#confusion-matrix-and-error-analysis)
8. [Trained Model Weights](#trained-model-weights)
9. [Prediction CSV Output](#prediction-csv-output)
10. [Installation and Execution](#installation-and-execution)
11. [Project Folder Structure](#project-folder-structure)

---

## Project Overview and Objectives

The goal of this project is to build, train, evaluate, and compare two image classification approaches on natural scene photographs:

1. **Baseline from Scratch (`CustomCNN`)**: Design and train a lightweight 3-block convolutional neural network (~8.48M parameters) directly on the target dataset without pretrained features.
2. **Transfer Learning & Fine-Tuning (`ResNet34`)**: Adapt a pretrained ResNet34 backbone (~21.29M parameters) using a two-stage training strategy—first training only the replaced classification head, then selectively unfreezing and fine-tuning `layer4` with a lower learning rate.
3. **Evaluation & Inference Pipeline**: Measure generalization on a held-out 3,000-image test set using accuracy, weighted F1-score, per-class metrics, confusion matrices, misclassified sample grids, and batch inference to CSV.

---

## Dataset Description and Folder Structure

The project uses the **Intel Image Classification** dataset covering **6 scene classes** (`buildings`, `forest`, `glacier`, `mountain`, `sea`, `street`), totaling **24,335 images**:

| Split | Directory | Image Count | Notes |
|---|---|---:|---|
| Training (original) | `dataset/seg_train/seg_train/` | 14,034 | Split 90% / 10% (`seed=42`) → **12,630 train** + **1,404 val** |
| Test | `dataset/seg_test/seg_test/` | 3,000 | Held-out labeled evaluation split |
| Prediction | `dataset/seg_pred/seg_pred/` | 7,301 | Unlabeled images for inference |

### Class Distribution

| Class | Training Pool (`seg_train`) | Test Set (`seg_test`) |
|---|---:|---:|
| `buildings` | 2,191 | 437 |
| `forest` | 2,271 | 474 |
| `glacier` | 2,404 | 553 |
| `mountain` | 2,512 | 525 |
| `sea` | 2,274 | 510 |
| `street` | 2,382 | 501 |
| **Total** | **14,034** | **3,000** |

### Expected Local Dataset Layout

> **Note:** The `dataset/` directory (~352 MB, 24,335 files) is excluded from Git via `.gitignore`. Download the [Intel Image Classification dataset](https://www.kaggle.com/datasets/puneet6060/intel-image-classification) and extract it so the nested folders match the layout below:

```text
dataset/
├── seg_train/
│   └── seg_train/
│       ├── buildings/
│       ├── forest/
│       ├── glacier/
│       ├── mountain/
│       ├── sea/
│       └── street/
├── seg_test/
│   └── seg_test/
│       ├── buildings/
│       ├── forest/
│       ├── glacier/
│       ├── mountain/
│       ├── sea/
│       └── street/
└── seg_pred/
    └── seg_pred/
        └── *.jpg
```

---

## Preprocessing Techniques

Defined in [`src/data.py`](src/data.py) and [`main.py`](main.py):

- **Input Resolution**: All images are resized to `128 × 128` (`IMAGE_SIZE = 128`).
- **Channel Normalization**: Standardized using ImageNet statistics (`mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`).
- **Training Pipeline (`train_transform`)**:
  - `transforms.Resize((128, 128))`
  - `transforms.RandomHorizontalFlip()`
  - `transforms.RandomRotation(10)`
  - `transforms.ToTensor()`
  - `transforms.Normalize(mean, std)`
- **Validation / Test / Prediction Pipeline (`eval_transform`)**:
  - `transforms.Resize((128, 128))`
  - `transforms.ToTensor()`
  - `transforms.Normalize(mean, std)`
- **Clean Validation Split**: Two `ImageFolder` views (`train_aug` and `train_eval`) are split with fixed seed `42` so that validation images never receive random flip/rotation augmentations.

---

## Model Architectures

### 1. Custom CNN (`CustomCNN` in [`src/models.py`](src/models.py))

A custom 3-block CNN built from scratch (**8,483,654 trainable parameters**):

- **Feature Extractor (`self.features`)**:
  - **Block 1**: `Conv2d(3 → 32, kernel_size=3, padding=1)` → `ReLU` → `MaxPool2d(2)` *(128×128 → 64×64)*
  - **Block 2**: `Conv2d(32 → 64, kernel_size=3, padding=1)` → `ReLU` → `MaxPool2d(2)` *(64×64 → 32×32)*
  - **Block 3**: `Conv2d(64 → 128, kernel_size=3, padding=1)` → `ReLU` → `MaxPool2d(2)` *(32×32 → 16×16)*
- **Classifier (`self.classifier`)**:
  - `Flatten()` *(128 × 16 × 16 = 32,768 features)*
  - `Linear(32768 → 256)` → `ReLU`
  - `Dropout(0.5)`
  - `Linear(256 → 6)`

### 2. ResNet34 Transfer Learning & Fine-Tuning (`create_resnet34` in [`src/models.py`](src/models.py) & [`src/train_resnet.py`](src/train_resnet.py))

An ImageNet-pretrained `resnet34` (`ResNet34_Weights.DEFAULT`, **21,287,750 total parameters**) with `model.fc` replaced by `nn.Linear(512, 6)`:

- **Phase 1 — Feature Extraction (2 epochs)**:
  - All convolutional backbone layers are frozen (`requires_grad = False`), with `layer1`–`layer4` kept in `.eval()` mode to preserve pretrained BatchNorm statistics.
  - Only the new linear classification head (`model.fc`) is trained using Adam (`lr = 0.001`).
- **Phase 2 — Fine-Tuning (3 epochs)**:
  - `model.layer4` is unfrozen (`requires_grad = True`) and switched to `.train()` mode, while `layer1`–`layer3` remain frozen in `.eval()` mode.
  - Trained jointly with discriminative learning rates: `layer4` at `lr = 0.00001` (`1e-5`) and `fc` at `lr = 0.0001` (`1e-4`).

---

## Training Configuration

| Parameter | Custom CNN | ResNet34 |
|---|---|---|
| Loss Function | `CrossEntropyLoss` | `CrossEntropyLoss` |
| Optimizer | `Adam` | `Adam` |
| Input Size | `128 × 128` | `128 × 128` |
| Batch Size | `16` | `8` *(sized for 4 GB VRAM in `main.py`)* |
| Epochs | `5` | `5` *(2 Head + 3 Fine-Tuning)* |
| Learning Rate | `0.001` | Phase 1: `1e-3` (`fc`) <br> Phase 2: `1e-5` (`layer4`), `1e-4` (`fc`) |
| Train / Val Split Seed | `42` (90% / 10%) | `42` (90% / 10%) |

### Epoch-by-Epoch Training History

Values recorded in [`src/plot_training_curves.py`](src/plot_training_curves.py):

| Epoch | Custom CNN Train Acc | Custom CNN Val Acc | Custom CNN Train Loss | Custom CNN Val Loss | ResNet34 Train Acc | ResNet34 Val Acc | ResNet34 Train Loss | ResNet34 Val Loss |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 61.27% | 72.36% | 1.0112 | 0.7536 | 84.22% | 87.89% | 0.4427 | 0.3163 |
| 2 | 74.13% | 79.13% | 0.7338 | 0.5786 | 87.59% | 89.03% | 0.3482 | 0.3010 |
| 3 *(FT)* | 78.24% | 82.83% | 0.6053 | 0.4937 | 83.17% | 89.74% | 0.4709 | 0.2810 |
| 4 *(FT)* | 80.80% | 82.34% | 0.5573 | 0.4971 | 87.53% | 89.89% | 0.3519 | 0.2686 |
| 5 *(FT)* | 81.79% | **84.19%** | 0.5095 | 0.4815 | 88.97% | **90.03%** | 0.3095 | 0.2686 |

*(Note: Epoch 3 marks the start of ResNet34 Phase 2 fine-tuning when `layer4` is unfrozen.)*

| Accuracy Curves | Loss Curves |
|---|---|
| ![Accuracy Curves](outputs/accuracy_curves.png) | ![Loss Curves](outputs/loss_curves.png) |

---

## Evaluation Results and Model Comparison

Evaluated across all **3,000 test images** in `dataset/seg_test/seg_test/`:

| Metric | Custom CNN | ResNet34 |
|---|---:|---:|
| Validation Accuracy | 84.19% | 90.03% |
| Test Accuracy | 83.97% | 91.10% |
| Weighted F1-score | 0.8379 | 0.9110 |
| Correct Test Predictions | 2,519 / 3,000 | 2,733 / 3,000 |

ResNet34 outperformed the from-scratch Custom CNN by **+7.13 percentage points** on test accuracy (`91.10%` vs. `83.97%`), correctly classifying **2,733 out of 3,000** test images compared to **2,519 out of 3,000** for Custom CNN.

### Per-Class Test Performance

| Class | Support | Custom CNN Precision | Custom CNN Recall | Custom CNN F1 | ResNet34 Precision | ResNet34 Recall | ResNet34 F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `buildings` | 437 | 0.9037 | 0.6659 | 0.7668 | 0.9351 | 0.8902 | 0.9121 |
| `forest` | 474 | 0.9485 | 0.9705 | 0.9593 | 0.9791 | 0.9873 | 0.9832 |
| `glacier` | 553 | 0.8515 | 0.7776 | 0.8129 | 0.8263 | 0.8861 | 0.8551 |
| `mountain` | 525 | 0.7760 | 0.8248 | 0.7996 | 0.8859 | 0.8286 | 0.8563 |
| `sea` | 510 | 0.7986 | 0.8863 | 0.8401 | 0.9520 | 0.9333 | 0.9426 |
| `street` | 501 | 0.8032 | 0.9042 | 0.8507 | 0.9100 | 0.9481 | 0.9286 |

---

## Confusion Matrix and Error Analysis

### Confusion Matrices

| Custom CNN Confusion Matrix | ResNet34 Confusion Matrix |
|---|---|
| ![Custom CNN Confusion Matrix](outputs/Custom_CNN_confusion_matrix.png) | ![ResNet34 Confusion Matrix](outputs/ResNet34_confusion_matrix.png) |

### Misclassified Sample Visualizations

| Custom CNN Errors (481 total; first 9 shown) | ResNet34 Errors (267 total; first 9 shown) |
|---|---|
| ![Custom CNN Misclassified Samples](outputs/Custom_CNN_errors.png) | ![ResNet34 Misclassified Samples](outputs/ResNet34_errors.png) |

### Key Error Patterns

1. **`buildings` vs. `street` (Urban Overlap)**:
   - **Custom CNN** struggled heavily with `buildings` recall (**66.59%**, 291/437), misclassifying **94** `buildings` images as `street` and **27** as `sea` (plus 24 `street` images as `buildings`).
   - **ResNet34** substantially resolved this bottleneck, raising `buildings` recall to **89.02%** (389/437) and cutting `buildings` → `street` errors from 94 down to **42** (with 22 `street` → `buildings`). As visible in `outputs/ResNet34_errors.png`, remaining mistakes often occur in wide urban scenes showing roadways, sidewalks, or waterfront reflections alongside building facades.
2. **`mountain` vs. `glacier` (Alpine Overlap)**:
   - Snow-covered peaks and rocky ice ridges create inherent visual ambiguity between `mountain` and `glacier`.
   - **Custom CNN** misclassified **79** `glacier` images as `mountain` and **48** `mountain` images as `glacier`, along with notable spillover into `sea` (33 `glacier` → `sea`, 41 `mountain` → `sea`).
   - **ResNet34** eliminated most `sea` confusion (only 16 `glacier` → `sea` and 3 `mountain` → `sea`) and improved `glacier` recall from 77.76% to **88.61%** (490/553), leaving `mountain` → `glacier` (**82**) and `glacier` → `mountain` (**41**) as the primary remaining error pair.
3. **Strongest Classes**:
   - `forest` achieved the highest F1-score in both models (**0.9593** for Custom CNN; **0.9832** for ResNet34, with only 6 misclassifications out of 474 test images).

---

## Trained Model Weights

Both trained PyTorch `state_dict` checkpoints are stored directly in `saved_models/`:

| File | Model | Size | Included in Repo |
|---|---|---:|---|
| [`saved_models/custom_cnn.pth`](saved_models/custom_cnn.pth) | `CustomCNN` | 32.37 MiB (33.94 MB) | Yes (direct Git tracking) |
| [`saved_models/resnet34_finetuned.pth`](saved_models/resnet34_finetuned.pth) | `ResNet34` (fine-tuned) | 81.34 MiB (85.29 MB) | Yes (direct Git tracking) |

Both files are under GitHub's 100 MB per-file limit (`resnet34_finetuned.pth` exceeds the 50 MB advisory threshold but pushes cleanly without Git LFS). Team members automatically receive both checkpoints upon cloning:

```bash
git clone https://github.com/M0maniiR0/intel-image-classification.git
```

---

## Prediction CSV Output

[`src/predict.py`](src/predict.py) loads `saved_models/resnet34_finetuned.pth` and runs batch inference (`batch_size=8`) on the first **30** sorted images (`sorted(image_paths)[:30]`) from `dataset/seg_pred/seg_pred/`, saving the results to [`outputs/seg_pred_predictions.csv`](outputs/seg_pred_predictions.csv) (`utf-8-sig` encoding).

### CSV Schema

| Column | Description |
|---|---|
| `filename` | Image filename from `dataset/seg_pred/seg_pred/` |
| `predicted_class` | Predicted scene label (`buildings`, `forest`, `glacier`, `mountain`, `sea`, or `street`) |
| `confidence` | Maximum softmax probability rounded to 4 decimal places |

Example rows from [`outputs/seg_pred_predictions.csv`](outputs/seg_pred_predictions.csv):

```csv
filename,predicted_class,confidence
10004.jpg,street,0.94
10005.jpg,mountain,0.7535
10012.jpg,street,0.9994
10013.jpg,mountain,0.8716
10017.jpg,glacier,0.637
```

---

## Installation and Execution

### 1. Clone and Set Up Environment

```bash
git clone https://github.com/M0maniiR0/intel-image-classification.git
cd intel-image-classification

python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

> If you have an NVIDIA GPU, install the CUDA-enabled PyTorch wheel matching your CUDA driver from [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/).

### 2. Verify GPU Availability

```bash
python check_gpu.py
```

### 3. Prepare Dataset (Required for Training / Evaluation / Prediction)

Place the Intel Image Classification dataset folders inside `dataset/` as described in [Dataset Description and Folder Structure](#dataset-description-and-folder-structure), then verify paths and class counts:

```bash
python -m src.data
```

### 4. Evaluate Saved Models (Using Pre-trained Checkpoints)

Run from the repository root so `src.*` module imports resolve cleanly:

```bash
python -m src.evaluate
```

### 5. Run Predictions on `seg_pred`

```bash
python -m src.predict
```

### 6. Re-plot Training Curves

```bash
python -m src.plot_training_curves
```

### 7. Optional: Retrain Models from Scratch

`main.py` contains the standalone end-to-end training script for both `CustomCNN` and `ResNet34`:

```bash
python main.py
```

---

## Project Folder Structure

```text
Deep L Project/
├── saved_models/
│   ├── custom_cnn.pth               # Custom CNN weights (32.37 MiB)
│   └── resnet34_finetuned.pth       # Fine-tuned ResNet34 weights (81.34 MiB)
├── src/
│   ├── __init__.py
│   ├── data.py                      # Dataset paths, transforms, 90/10 split, DataLoaders
│   ├── models.py                    # CustomCNN and create_resnet34 architectures
│   ├── train_custom.py              # Training & validation helpers for CustomCNN
│   ├── train_resnet.py              # Two-phase training & fine-tuning helpers for ResNet34
│   ├── evaluate.py                  # Test evaluation, confusion matrices, error plots
│   ├── predict.py                   # Inference on seg_pred -> seg_pred_predictions.csv
│   └── plot_training_curves.py      # Accuracy & loss curve generation from training history
├── outputs/
│   ├── accuracy_curves.png
│   ├── loss_curves.png
│   ├── Custom_CNN_confusion_matrix.png
│   ├── Custom_CNN_errors.png
│   ├── ResNet34_confusion_matrix.png
│   ├── ResNet34_errors.png
│   └── seg_pred_predictions.csv     # 30 sample predictions from ResNet34
├── check_gpu.py                     # PyTorch & CUDA availability check
├── main.py                          # Standalone training pipeline for both models
├── requirements.txt                 # Python package dependencies
├── .gitignore                       # Excludes dataset/, .venv/, .idea/, __pycache__/, secrets
└── README.md                        # Project documentation
```

*(Local-only directories excluded by `.gitignore`: `dataset/`, `.venv/`, `.idea/`, and `src/__pycache__/`.)*
