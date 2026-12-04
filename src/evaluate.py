
from pathlib import Path

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from PIL import Image

from src.data import get_dataloaders
from src.models import CustomCNN, create_resnet34


# ==========================================
# 1. Configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "saved_models"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CLASSES = [
    "buildings",
    "forest",
    "glacier",
    "mountain",
    "sea",
    "street"
]


# ==========================================
# 2. Load Saved Models
# ==========================================

def load_models():

    custom_model = CustomCNN().to(DEVICE)

    custom_state = torch.load(
        MODEL_DIR / "custom_cnn.pth",
        map_location=DEVICE,
        weights_only=True
    )

    custom_model.load_state_dict(custom_state)
    custom_model.eval()

    resnet_model = create_resnet34(
        num_classes=6,
        pretrained=False
    ).to(DEVICE)

    resnet_state = torch.load(
        MODEL_DIR / "resnet34_finetuned.pth",
        map_location=DEVICE,
        weights_only=True
    )

    resnet_model.load_state_dict(resnet_state)
    resnet_model.eval()

    return custom_model, resnet_model


# ==========================================
# 3. Get Predictions
# ==========================================

def get_predictions(model, loader):

    all_predictions = []
    all_labels = []

    model.eval()

    with torch.inference_mode():

        for images, labels in loader:

            images = images.to(DEVICE)

            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_labels.extend(labels.tolist())

    return all_labels, all_predictions


# ==========================================
# 4. Evaluate Model
# ==========================================

def evaluate_model(model, loader, model_name):

    y_true, y_pred = get_predictions(model, loader)

    accuracy = accuracy_score(y_true, y_pred)

    print(f"\n{'='*45}")
    print(f"{model_name} TEST RESULTS")
    print(f"{'='*45}")

    print(f"Test Accuracy: {accuracy * 100:.2f}%")

    print("\nClassification Report:")

    print(classification_report(
        y_true,
        y_pred,
        target_names=CLASSES,
        digits=4,
        zero_division=0
    ))

    return y_true, y_pred, accuracy


# ==========================================
# 5. Confusion Matrix
# ==========================================

def plot_confusion_matrix(y_true, y_pred, model_name):

    cm = confusion_matrix(
        y_true,
        y_pred
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=CLASSES
    )

    fig, ax = plt.subplots(figsize=(9, 7))

    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45,
        values_format="d"
    )

    plt.title(f"{model_name} - Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{model_name}_confusion_matrix.png",
        dpi=300
    )

    plt.show()


# ==========================================
# 6. Display Misclassified Images
# ==========================================

def show_errors(model, test_dataset, model_name, y_true, y_pred):

    wrong_indices = [
        i for i in range(len(y_true))
        if y_true[i] != y_pred[i]
    ]

    print(
        f"\n{model_name} Misclassified Images:",
        len(wrong_indices)
    )

    selected_errors = wrong_indices[:9]

    fig, axes = plt.subplots(3, 3, figsize=(13, 11))

    for ax, idx in zip(axes.flat, selected_errors):

        image_path, true_label = test_dataset.samples[idx]

        predicted_label = y_pred[idx]

        img = Image.open(image_path).convert("RGB")

        ax.imshow(img)

        ax.set_title(
            f"True: {CLASSES[true_label]}\n"
            f"Predicted: {CLASSES[predicted_label]}"
        )

        ax.axis("off")

    for ax in axes.flat[len(selected_errors):]:
        ax.axis("off")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{model_name}_errors.png",
        dpi=300
    )

    plt.show()


# ==========================================
# 7. Main Evaluation
# ==========================================

if __name__ == "__main__":

    print("Device:", DEVICE)

    train_loader, val_loader, test_loader = (
        get_dataloaders()
    )

    custom_model, resnet_model = load_models()

    # Custom CNN
    y_true_custom, y_pred_custom, custom_acc = (
        evaluate_model(
            custom_model,
            test_loader,
            "Custom_CNN"
        )
    )

    plot_confusion_matrix(
        y_true_custom,
        y_pred_custom,
        "Custom_CNN"
    )

    show_errors(
        custom_model,
        test_loader.dataset,
        "Custom_CNN",
        y_true_custom,
        y_pred_custom
    )

    # ResNet34
    y_true_resnet, y_pred_resnet, resnet_acc = (
        evaluate_model(
            resnet_model,
            test_loader,
            "ResNet34"
        )
    )

    plot_confusion_matrix(
        y_true_resnet,
        y_pred_resnet,
        "ResNet34"
    )

    show_errors(
        resnet_model,
        test_loader.dataset,
        "ResNet34",
        y_true_resnet,
        y_pred_resnet
    )

    # Comparison
    print("\nFINAL MODEL COMPARISON")
    print(f"Custom CNN: {custom_acc * 100:.2f}%")
    print(f"ResNet34: {resnet_acc * 100:.2f}%")

