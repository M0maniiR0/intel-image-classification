
from pathlib import Path
from collections import Counter
from PIL import Image
import matplotlib.pyplot as plt

# 1. Dataset paths
BASE_DIR = Path(__file__).resolve().parent

TRAIN_DIR = BASE_DIR / "dataset" / "seg_train" / "seg_train"
TEST_DIR = BASE_DIR / "dataset" / "seg_test" / "seg_test"
PRED_DIR = BASE_DIR / "dataset" / "seg_pred" / "seg_pred"

# 2. Classes
classes = [
    "buildings",
    "forest",
    "glacier",
    "mountain",
    "sea",
    "street"
]

# 3. Check paths
for path in [TRAIN_DIR, TEST_DIR, PRED_DIR]:
    print(path.name, "Exists:", path.exists())

# 4. Count images
def count_images(folder):
    counts = {}

    for class_name in classes:
        class_path = folder / class_name

        if class_path.exists():
            counts[class_name] = len([
                f for f in class_path.iterdir()
                if f.suffix.lower() in [".jpg", ".jpeg", ".png"]
            ])
        else:
            counts[class_name] = 0

    return counts


train_counts = count_images(TRAIN_DIR)
test_counts = count_images(TEST_DIR)

print("\nTraining Distribution:")
print(train_counts)

print("\nTesting Distribution:")
print(test_counts)

# 5. Plot class distribution
plt.figure(figsize=(10, 5))

plt.bar(train_counts.keys(), train_counts.values())

plt.title("Training Dataset Class Distribution")
plt.xlabel("Classes")
plt.ylabel("Number of Images")
plt.xticks(rotation=30)

plt.tight_layout()
plt.show()

# 6. Display sample images
fig, axes = plt.subplots(2, 3, figsize=(12, 8))

for ax, class_name in zip(axes.flat, classes):

    image_folder = TRAIN_DIR / class_name

    images = list(image_folder.glob("*"))

    if images:
        img = Image.open(images[0]).convert("RGB")

        ax.imshow(img)
        ax.set_title(class_name)
        ax.axis("off")

plt.tight_layout()
plt.show()

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Image configuration
IMAGE_SIZE = 128
BATCH_SIZE = 16

# ImageNet normalization
mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]

# Training transformations
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

# Validation transformations
eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

# Load datasets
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

# Split training data into 90% train and 10% validation
generator = torch.Generator().manual_seed(42)

train_size = int(0.9 * len(train_aug))
val_size = len(train_aug) - train_size

train_subset, _ = random_split(
    train_aug,
    [train_size, val_size],
    generator=generator
)

_, val_indices = random_split(
    train_eval,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)

val_subset = torch.utils.data.Subset(
    train_eval, val_indices.indices
)

# DataLoaders
train_loader = DataLoader(
    train_subset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_subset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Device:", device)
print("Classes:", train_aug.classes)
print("Training images:", len(train_subset))
print("Validation images:", len(val_subset))
print("Testing images:", len(test_dataset))

# Test one batch
images, labels = next(iter(train_loader))

print("Image batch shape:", images.shape)
print("Labels shape:", labels.shape)
print("Batch device test:", images.to(device).device)

import torch.nn as nn
import torch.optim as optim

class CustomCNN(nn.Module):

    def __init__(self, num_classes=6):
        super(CustomCNN, self).__init__()

        self.features = nn.Sequential(

            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(128 * 16 * 16, 256),
            nn.ReLU(),

            nn.Dropout(0.5),

            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# Initialize model
model = CustomCNN().to(device)

# Loss function
criterion = nn.CrossEntropyLoss()

# Optimizer
optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

# Model summary
print(model)

# Test forward pass
images, labels = next(iter(train_loader))
images = images.to(device)

outputs = model(images)

print("Input shape:", images.shape)
print("Output shape:", outputs.shape)
print("Model device:", next(model.parameters()).device)


import time

EPOCHS = 5

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)

        # Clear old gradients
        optimizer.zero_grad()

        # Forward propagation
        outputs = model(images)

        # Calculate loss
        loss = criterion(outputs, labels)

        # Backpropagation
        loss.backward()

        # Update weights
        optimizer.step()

        total_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    epoch_loss = total_loss / total
    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy


def evaluate(model, loader, criterion, device):
    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


# Training history
history = {
    "train_loss": [],
    "train_acc": [],
    "val_loss": [],
    "val_acc": []
}

for epoch in range(EPOCHS):

    start_time = time.time()

    train_loss, train_acc = train_one_epoch(
        model, train_loader, criterion, optimizer, device
    )

    val_loss, val_acc = evaluate(
        model, val_loader, criterion, device
    )

    history["train_loss"].append(train_loss)
    history["train_acc"].append(train_acc)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Train Acc: {train_acc:.4f} "
        f"Val Loss: {val_loss:.4f} "
        f"Val Acc: {val_acc:.4f} "
        f"Time: {time.time()-start_time:.1f}s"
    )

# Save model
torch.save(model.state_dict(), "saved_models/custom_cnn.pth")
print("Model saved successfully!")

from torchvision.models import resnet34, ResNet34_Weights

# 1. Load pretrained ResNet34
weights = ResNet34_Weights.DEFAULT

resnet = resnet34(weights=weights)

# 2. Freeze all pretrained layers
for param in resnet.parameters():
    param.requires_grad = False

# 3. Replace the final classification layer
resnet.fc = nn.Linear(resnet.fc.in_features, 6)

resnet = resnet.to(device)

# Smaller batch for 4GB GPU
BATCH_SIZE_RESNET = 8

train_loader_resnet = DataLoader(
    train_subset,
    batch_size=BATCH_SIZE_RESNET,
    shuffle=True,
    num_workers=0
)

val_loader_resnet = DataLoader(
    val_subset,
    batch_size=BATCH_SIZE_RESNET,
    shuffle=False,
    num_workers=0
)

# 4. Training function
def train_resnet_epoch(model, loader, criterion, optimizer,
                       device, train_layer4=False):

    model.train()

    # Keep earlier frozen layers in evaluation mode
    model.layer1.eval()
    model.layer2.eval()
    model.layer3.eval()

    if not train_layer4:
        model.layer4.eval()

    total_loss = 0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


# 5. Phase 1: Train classification head
criterion_resnet = nn.CrossEntropyLoss()

optimizer_resnet = optim.Adam(
    resnet.fc.parameters(),
    lr=0.001
)

print("\nPHASE 1: Feature Extraction")

for epoch in range(2):

    train_loss, train_acc = train_resnet_epoch(
        resnet, train_loader_resnet,
        criterion_resnet, optimizer_resnet,
        device, train_layer4=False
    )

    val_loss, val_acc = evaluate(
        resnet, val_loader_resnet,
        criterion_resnet, device
    )

    print(
        f"Head Epoch [{epoch+1}/2] "
        f"Train Acc: {train_acc:.4f} "
        f"Val Acc: {val_acc:.4f} "
        f"Train Loss: {train_loss:.4f} "
        f"Val Loss: {val_loss:.4f}"
    )


# 6. Phase 2: Fine-Tuning
print("\nPHASE 2: Fine-Tuning")

# Unfreeze the last ResNet block
for param in resnet.layer4.parameters():
    param.requires_grad = True

optimizer_resnet = optim.Adam([
    {"params": resnet.layer4.parameters(), "lr": 0.00001},
    {"params": resnet.fc.parameters(), "lr": 0.0001}
])

for epoch in range(3):

    train_loss, train_acc = train_resnet_epoch(
        resnet, train_loader_resnet,
        criterion_resnet, optimizer_resnet,
        device, train_layer4=True
    )

    val_loss, val_acc = evaluate(
        resnet, val_loader_resnet,
        criterion_resnet, device
    )

    print(
        f"Fine-Tune Epoch [{epoch+1}/3] "
        f"Train Acc: {train_acc:.4f} "
        f"Val Acc: {val_acc:.4f} "
        f"Train Loss: {train_loss:.4f} "
        f"Val Loss: {val_loss:.4f}"
    )


# 7. Save ResNet model
torch.save(resnet.state_dict(), "saved_models/resnet34_finetuned.pth")

print("ResNet34 saved successfully!")
