
import torch
import torch.nn as nn
import torch.optim as optim
import time

from src.train_custom import evaluate_model


def train_resnet_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    train_layer4=False
):

    model.train()

    # Keep frozen layers in evaluation mode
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


def train_resnet34(
    model,
    train_loader,
    val_loader,
    device,
    head_epochs=2,
    finetune_epochs=3
):

    criterion = nn.CrossEntropyLoss()

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": []
    }

    # ==================================
    # PHASE 1: Feature Extraction
    # ==================================

    print("\nPHASE 1: Feature Extraction")

    for param in model.parameters():
        param.requires_grad = False

    for param in model.fc.parameters():
        param.requires_grad = True

    optimizer = optim.Adam(
        model.fc.parameters(),
        lr=0.001
    )

    for epoch in range(head_epochs):

        start_time = time.time()

        train_loss, train_acc = train_resnet_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            train_layer4=False
        )

        val_loss, val_acc = evaluate_model(
            model,
            val_loader,
            criterion,
            device
        )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"Head Epoch [{epoch+1}/{head_epochs}] "
            f"Train Acc: {train_acc:.4f} "
            f"Val Acc: {val_acc:.4f} "
            f"Train Loss: {train_loss:.4f} "
            f"Val Loss: {val_loss:.4f} "
            f"Time: {time.time()-start_time:.1f}s"
        )

    # ==================================
    # PHASE 2: Fine-Tuning
    # ==================================

    print("\nPHASE 2: Fine-Tuning")

    for param in model.layer4.parameters():
        param.requires_grad = True

    optimizer = optim.Adam([
        {
            "params": model.layer4.parameters(),
            "lr": 0.00001
        },
        {
            "params": model.fc.parameters(),
            "lr": 0.0001
        }
    ])

    for epoch in range(finetune_epochs):

        start_time = time.time()

        train_loss, train_acc = train_resnet_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            train_layer4=True
        )

        val_loss, val_acc = evaluate_model(
            model,
            val_loader,
            criterion,
            device
        )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"Fine-Tune Epoch [{epoch+1}/{finetune_epochs}] "
            f"Train Acc: {train_acc:.4f} "
            f"Val Acc: {val_acc:.4f} "
            f"Train Loss: {train_loss:.4f} "
            f"Val Loss: {val_loss:.4f} "
            f"Time: {time.time()-start_time:.1f}s"
        )

    return model, history
