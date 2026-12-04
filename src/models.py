
import torch
import torch.nn as nn

from torchvision.models import resnet34, ResNet34_Weights


# ==========================================
# 1. Custom CNN Architecture
# ==========================================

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
            nn.MaxPool2d(2)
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


# ==========================================
# 2. ResNet34 Architecture
# ==========================================

def create_resnet34(num_classes=6, pretrained=False):

    if pretrained:
        weights = ResNet34_Weights.DEFAULT
    else:
        weights = None

    model = resnet34(weights=weights)

    # Replace original ImageNet classifier
    model.fc = nn.Linear(
        model.fc.in_features,
        num_classes
    )

    return model


# ==========================================
# 3. Model Testing
# ==========================================

if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    custom_model = CustomCNN().to(device)

    resnet_model = create_resnet34(
        num_classes=6,
        pretrained=False
    ).to(device)

    sample = torch.randn(2, 3, 128, 128).to(device)

    with torch.no_grad():

        custom_output = custom_model(sample)
        resnet_output = resnet_model(sample)

    print("Device:", device)

    print("Custom CNN Output:", custom_output.shape)

    print("ResNet34 Output:", resnet_output.shape)

    print("Both models initialized successfully!")
