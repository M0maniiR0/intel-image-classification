
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


# ==========================================
# 1. Dataset Paths
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_DIR = BASE_DIR / "dataset" / "seg_train" / "seg_train"
TEST_DIR = BASE_DIR / "dataset" / "seg_test" / "seg_test"
PRED_DIR = BASE_DIR / "dataset" / "seg_pred" / "seg_pred"

CLASSES = [
    "buildings",
    "forest",
    "glacier",
    "mountain",
    "sea",
    "street"
]


# ==========================================
# 2. Configuration
# ==========================================

IMAGE_SIZE = 128
BATCH_SIZE = 16
RANDOM_SEED = 42

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


# ==========================================
# 3. Check Dataset Paths
# ==========================================

def check_paths():

    paths = {
        "Train": TRAIN_DIR,
        "Test": TEST_DIR,
        "Prediction": PRED_DIR
    }

    for name, path in paths.items():

        if not path.exists():
            raise FileNotFoundError(
                f"{name} directory not found: {path}"
            )

        print(f"{name} directory exists: True")


# ==========================================
# 4. Count Images
# ==========================================

def count_images(folder):

    counts = {}

    for class_name in CLASSES:

        class_path = folder / class_name

        if class_path.exists():

            counts[class_name] = len([
                file for file in class_path.iterdir()
                if file.suffix.lower() in
                [".jpg", ".jpeg", ".png"]
            ])

        else:
            counts[class_name] = 0

    return counts


# ==========================================
# 5. Image Transformations
# ==========================================

train_transform = transforms.Compose([

    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.RandomHorizontalFlip(),

    transforms.RandomRotation(10),

    transforms.ToTensor(),

    transforms.Normalize(MEAN, STD)

])


eval_transform = transforms.Compose([

    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.ToTensor(),

    transforms.Normalize(MEAN, STD)

])


# ==========================================
# 6. Load Datasets
# ==========================================

def load_datasets():

    check_paths()

    train_aug = datasets.ImageFolder(
        TRAIN_DIR,
        transform=train_transform
    )

    train_eval = datasets.ImageFolder(
        TRAIN_DIR,
        transform=eval_transform
    )

    test_dataset = datasets.ImageFolder(
        TEST_DIR,
        transform=eval_transform
    )

    # Reproducible 90/10 split
    generator = torch.Generator().manual_seed(
        RANDOM_SEED
    )

    indices = torch.randperm(
        len(train_aug),
        generator=generator
    ).tolist()

    train_size = int(0.9 * len(indices))

    train_indices = indices[:train_size]
    val_indices = indices[train_size:]

    train_subset = Subset(
        train_aug,
        train_indices
    )

    val_subset = Subset(
        train_eval,
        val_indices
    )

    return (
        train_subset,
        val_subset,
        test_dataset
    )


# ==========================================
# 7. Create DataLoaders
# ==========================================

def get_dataloaders(batch_size=BATCH_SIZE):

    train_dataset, val_dataset, test_dataset = (
        load_datasets()
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    return (
        train_loader,
        val_loader,
        test_loader
    )


# ==========================================
# 8. Dataset Information
# ==========================================

def print_dataset_info():

    print("\nTraining Distribution:")
    print(count_images(TRAIN_DIR))

    print("\nTesting Distribution:")
    print(count_images(TEST_DIR))

    train_loader, val_loader, test_loader = (
        get_dataloaders()
    )

    print("\nDataset Summary:")
    print("Classes:", CLASSES)

    print("Training Images:", len(train_loader.dataset))
    print("Validation Images:", len(val_loader.dataset))
    print("Testing Images:", len(test_loader.dataset))

    images, labels = next(iter(train_loader))

    print("\nBatch Information:")
    print("Image Shape:", images.shape)
    print("Labels Shape:", labels.shape)


# ==========================================
# 9. Testing
# ==========================================

if __name__ == "__main__":

    print_dataset_info()
