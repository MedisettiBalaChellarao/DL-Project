# models2.py
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from torchvision import models as pt_models
from torchvision.models import VGG16_Weights

IMAGE_SIZE = 224  # your Preprocess.py resizes to 224x224
FLATTEN_DIM = IMAGE_SIZE * IMAGE_SIZE * 3  # 224 * 224 * 3


class BinaryClassifier(nn.Module):
    def __init__(self):
        super(BinaryClassifier, self).__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(FLATTEN_DIM, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)


class MultiClassClassifier(nn.Module):
    def __init__(self, num_classes):
        super(MultiClassClassifier, self).__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(FLATTEN_DIM, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.network(x)


def get_model(task_type, num_classes=None):
    if task_type == "binary":
        return BinaryClassifier()
    elif task_type == "multi":
        if num_classes is None:
            raise ValueError("num_classes must be specified for multi class classification")
        return MultiClassClassifier(num_classes)
    else:
        raise ValueError("Invalid task type, choose 'binary' or 'multi'.")


def get_optimizer(optimizer_name, model, lr=0.001):
    if optimizer_name == "SGD":
        return optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    elif optimizer_name == "Adam":
        return optim.Adam(model.parameters(), lr=lr)
    elif optimizer_name == "RMSprop":
        return optim.RMSprop(model.parameters(), lr=lr)
    else:
        raise ValueError("Invalid optimizer name. Choose 'SGD', 'Adam', or 'RMSprop'.")


class CNNClassifier(nn.Module):
    def __init__(self, num_classes=7):
        super(CNNClassifier, self).__init__()

        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),   # 224 -> 112

            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),   # 112 -> 56

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),   # 56 -> 28
        )

        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 28 * 28, 256),  # ✅ fixed from 64*16*16
            nn.ReLU(),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x


class CNNClassifier_with_regularization(nn.Module):
    def __init__(self, num_classes=7):
        super(CNNClassifier_with_regularization, self).__init__()

        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),   # 224 -> 112

            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),   # 112 -> 56

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),   # 56 -> 28
        )

        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 28 * 28, 256),  # ✅ fixed
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x


class VGGClassifier(nn.Module):
    def __init__(self, num_classes):
        super(VGGClassifier, self).__init__()

        self.model = pt_models.vgg16(weights=VGG16_Weights.IMAGENET1K_V1)

        for param in self.model.features.parameters():
            param.requires_grad = False

        in_features = self.model.classifier[-1].in_features
        self.model.classifier[-1] = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.model(x)


class AlexClassifier(nn.Module):
    def __init__(self, num_classes):
        super(AlexClassifier, self).__init__()

        self.model = pt_models.alexnet(weights=pt_models.AlexNet_Weights.IMAGENET1K_V1)

        for param in self.model.features.parameters():
            param.requires_grad = False

        in_features = self.model.classifier[-1].in_features
        self.model.classifier[-1] = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.model(x)


def visualize_layer_outputs(model, input_image, layers_to_visualize=None, max_features=16):
    model.eval()
    x = input_image.to(next(model.parameters()).device)

    if layers_to_visualize is None:
        layers_to_visualize = [0, 3, 6]

    with torch.no_grad():
        for idx, layer in enumerate(model.conv_layers):
            x = layer(x)
            if idx in layers_to_visualize:
                num_features = min(x.shape[1], max_features)
                plt.figure(figsize=(12, 6))
                for i in range(num_features):
                    plt.subplot(4, 4, i + 1)
                    plt.imshow(x[0, i].cpu().numpy(), cmap="viridis")
                    plt.axis('off')
                plt.suptitle(f"Layer {idx} Feature Maps")
                plt.show()


class AutoEncoder(nn.Module):
    def __init__(self, encoded_dim=256):
        super(AutoEncoder, self).__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, 4, stride=2, padding=1),   # 224 -> 112
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1), # 112 -> 56
            nn.ReLU(),
            nn.Conv2d(128, 256, 4, stride=2, padding=1),# 56 -> 28
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(256*28*28, encoded_dim)
        )
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(encoded_dim, 256*28*28),
            nn.ReLU(),
            nn.Unflatten(1, (256, 28, 28)),
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1), # 56
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),  # 112
            nn.ReLU(),
            nn.ConvTranspose2d(64, 3, 4, stride=2, padding=1),    # 224
            nn.Sigmoid()
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return encoded, decoded


class ResNetClassifier(nn.Module):
    def __init__(self, num_classes=7, encoded_dim=256):
        super(ResNetClassifier, self).__init__()
        self.resnet = pt_models.resnet18(weights=None)
        self.resnet.fc = nn.Linear(512, num_classes)
        self.feature_adapter = nn.Linear(encoded_dim, 512)

    def forward(self, encoded_features):
        adapted_features = self.feature_adapter(encoded_features)
        out = self.resnet.fc(adapted_features)
        return out


class EncoderClassifierWrapper(nn.Module):
    def __init__(self, autoencoder, classifier):
        super().__init__()
        self.encoder = autoencoder.encoder
        self.classifier = classifier

    def forward(self, x):
        with torch.no_grad():
            encoded = self.encoder(x)
        out = self.classifier(encoded)
        return out


def visualize_reconstruction(model, dataloader, device, num_images=6):
    model.eval()
    data_iter = iter(dataloader)
    images, _ = next(data_iter)
    images = images.to(device)

    with torch.no_grad():
        encoded, outputs = model(images)

    images = images.cpu()
    outputs = outputs.cpu()

    # If you are not normalizing, you can skip de-normalization
    images = images.clamp(0, 1)
    outputs = outputs.clamp(0, 1)

    fig, axes = plt.subplots(2, num_images, figsize=(12, 4))
    for i in range(num_images):
        axes[0, i].imshow(images[i].permute(1, 2, 0).squeeze())
        axes[0, i].set_title("Original")
        axes[0, i].axis("off")

        axes[1, i].imshow(outputs[i].permute(1, 2, 0).squeeze())
        axes[1, i].set_title("Reconstructed")
        axes[1, i].axis("off")

    plt.show()
