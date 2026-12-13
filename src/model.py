import torch
import torch.nn as nn
import torchvision.models as models


RESNET50_WEIGHTS = models.ResNet50_Weights.IMAGENET1K_V2


class MyCNN(nn.Module):
    def __init__(self, n_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            # Convolution 1
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32, track_running_stats=True),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Convolution 2
            nn.Conv2d(32, 64, kernel_size=3),
            nn.BatchNorm2d(64, track_running_stats=True),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Convolution 3
            nn.Conv2d(64, 128, kernel_size=3),
            nn.BatchNorm2d(128, track_running_stats=True),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Convolution 5
            nn.Conv2d(128, 256, kernel_size=3),
            nn.BatchNorm2d(256, track_running_stats=True),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, n_classes)
        )

    def forward(self, X):
        return self.net(X)


class ResNetCustomCNNFE(nn.Module):
    def __init__(self, n_classes: int, weights=RESNET50_WEIGHTS):
        super().__init__()
        backbone = models.resnet50(weights=weights)

        for p in backbone.parameters():
            p.requires_grad = False

        backbone.fc = nn.Linear(backbone.fc.in_features, n_classes)
        self.net = backbone

    def forward(self, X):
        return self.net(X)

    def train(self, mode=True):
        super().train(mode)
        self.net.eval()
        self.net.fc.train(mode)

        return self


class ResNetCustomCNNFT(nn.Module):
    def __init__(self, n_classes: int, weights=RESNET50_WEIGHTS):
        super().__init__()
        backbone = models.resnet50(weights=weights)

        for p in backbone.parameters():
            p.requires_grad = False

        for p in backbone.layer4.parameters():
            p.requires_grad = True

        backbone.fc = nn.Linear(backbone.fc.in_features, n_classes)
        self.net = backbone

    def forward(self, X):
        return self.net(X)

    def train(self, mode=True):
        super().train(mode)
        self.net.eval()
        self.net.layer4.train(mode)
        self.net.fc.train(mode)

        return self
