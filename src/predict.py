
from pathlib import Path
import csv

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image

from src.data import eval_transform, CLASSES
from src.models import create_resnet34


# ==========================================
# 1. Device
# ==========================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Using device: {DEVICE}")


# ==========================================
# 2. Project paths
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

PREDICTION_DIR = (
    BASE_DIR / "dataset" / "seg_pred" / "seg_pred"
)

MODEL_PATH = (
    BASE_DIR / "saved_models" / "resnet34_finetuned.pth"
)

OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 3. Prediction Dataset
# ==========================================

class PredictionDataset(Dataset):

    def __init__(self, folder, transform):

        self.transform = transform

        extensions = [
            "*.jpg",
            "*.jpeg",
            "*.png",
            "*.bmp"
        ]

        self.image_paths = []

        for ext in extensions:
            self.image_paths.extend(folder.glob(ext))

        self.image_paths = sorted(self.image_paths)[:30]

        if len(self.image_paths) == 0:
            raise FileNotFoundError(
                f"No images found in: {folder}"
            )

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):

        image_path = self.image_paths[index]

        image = Image.open(image_path).convert("RGB")

        image = self.transform(image)

        return image, image_path.name


# ==========================================
# 4. Load trained ResNet34
# ==========================================

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    print("\nLoading ResNet34...")

    model = create_resnet34(
        num_classes=len(CLASSES),
        pretrained=False
    )

    state_dict = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()

    print("Model loaded successfully!")

    return model


# ==========================================
# 5. Make predictions
# ==========================================

def predict():

    model = load_model()

    dataset = PredictionDataset(
        folder=PREDICTION_DIR,
        transform=eval_transform
    )

    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=False
    )

    results = []

    print(f"\nNumber of images: {len(dataset)}")
    print("Starting predictions...\n")

    with torch.inference_mode():

        for images, filenames in loader:

            images = images.to(DEVICE)

            outputs = model(images)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            confidences, predictions = probabilities.max(
                dim=1
            )

            for filename, prediction, confidence in zip(
                filenames,
                predictions.cpu().tolist(),
                confidences.cpu().tolist()
            ):

                results.append({
                    "filename": filename,
                    "predicted_class": CLASSES[prediction],
                    "confidence": round(confidence, 4)
                })

    # ======================================
    # 6. Save CSV
    # ======================================

    csv_path = OUTPUT_DIR / "seg_pred_predictions.csv"

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "filename",
                "predicted_class",
                "confidence"
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    # ======================================
    # 7. Display results
    # ======================================

    print("\nPREDICTION RESULTS")
    print("=" * 50)

    for result in results:

        print(
            f"{result['filename']} -> "
            f"{result['predicted_class']} "
            f"(Confidence: {result['confidence']:.2%})"
        )

    print("\n" + "=" * 50)
    print(f"Total predictions: {len(results)}")
    print(f"CSV saved successfully:\n{csv_path}")


# ==========================================
# 8. Main
# ==========================================

if __name__ == "__main__":
    predict()
