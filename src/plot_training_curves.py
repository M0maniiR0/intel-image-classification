
from pathlib import Path
import matplotlib.pyplot as plt


# ==========================================
# 1. Project paths
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. Custom CNN training history
# ==========================================

custom_history = {
    "train_acc": [0.6127, 0.7413, 0.7824, 0.8080, 0.8179],
    "val_acc":   [0.7236, 0.7913, 0.8283, 0.8234, 0.8419],
    "train_loss": [1.0112, 0.7338, 0.6053, 0.5573, 0.5095],
    "val_loss":   [0.7536, 0.5786, 0.4937, 0.4971, 0.4815]
}


# ==========================================
# 3. ResNet34 training history
# ==========================================

resnet_history = {
    "train_acc": [0.8422, 0.8759, 0.8317, 0.8753, 0.8897],
    "val_acc":   [0.8789, 0.8903, 0.8974, 0.8989, 0.9003],
    "train_loss": [0.4427, 0.3482, 0.4709, 0.3519, 0.3095],
    "val_loss":   [0.3163, 0.3010, 0.2810, 0.2686, 0.2686]
}


# ==========================================
# 4. Plot Accuracy Curves
# ==========================================

def plot_accuracy():

    plt.figure(figsize=(9, 6))

    epochs = range(1, 6)

    plt.plot(
        epochs,
        custom_history["train_acc"],
        marker="o",
        label="Custom CNN - Train"
    )

    plt.plot(
        epochs,
        custom_history["val_acc"],
        marker="o",
        label="Custom CNN - Validation"
    )

    plt.plot(
        epochs,
        resnet_history["train_acc"],
        marker="s",
        label="ResNet34 - Train"
    )

    plt.plot(
        epochs,
        resnet_history["val_acc"],
        marker="s",
        label="ResNet34 - Validation"
    )

    plt.title("Training and Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.xticks(list(epochs))
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "accuracy_curves.png",
        dpi=300
    )

    plt.show()


# ==========================================
# 5. Plot Loss Curves
# ==========================================

def plot_loss():

    plt.figure(figsize=(9, 6))

    epochs = range(1, 6)

    plt.plot(
        epochs,
        custom_history["train_loss"],
        marker="o",
        label="Custom CNN - Train"
    )

    plt.plot(
        epochs,
        custom_history["val_loss"],
        marker="o",
        label="Custom CNN - Validation"
    )

    plt.plot(
        epochs,
        resnet_history["train_loss"],
        marker="s",
        label="ResNet34 - Train"
    )

    plt.plot(
        epochs,
        resnet_history["val_loss"],
        marker="s",
        label="ResNet34 - Validation"
    )

    plt.title("Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.xticks(list(epochs))
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "loss_curves.png",
        dpi=300
    )

    plt.show()


# ==========================================
# 6. Main
# ==========================================

if __name__ == "__main__":

    print("Generating training curves...")

    plot_accuracy()
    plot_loss()

    print("\nTraining curves saved successfully!")
    print(f"Output directory: {OUTPUT_DIR}")
