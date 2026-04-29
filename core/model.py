import torch
import torch.nn as nn


class ResBlock(nn.Module):
    """Standard residual block with two 3x3 convolutions and a skip connection."""
    def __init__(self, in_chn, out_chn, stride=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_chn, out_chn, 3, stride, 1, bias=False),
            nn.BatchNorm2d(out_chn),
            nn.ReLU(),
            nn.Conv2d(out_chn, out_chn, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_chn)
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or in_chn != out_chn:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_chn, out_chn, 1, stride, bias=False),
                nn.BatchNorm2d(out_chn)
            )
    def forward(self, x):
        return torch.relu(self.conv(x) + self.shortcut(x))


def build_backbone():
    """Construct the 4-block ResNet backbone used in all experiments."""
    return nn.Sequential(
        nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False),
        nn.BatchNorm2d(64), nn.ReLU(),
        nn.MaxPool2d(3, stride=2, padding=1),
        ResBlock(64, 64),
        ResBlock(64, 128, stride=2),
        ResBlock(128, 256, stride=2),
        ResBlock(256, 512, stride=2),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten()
    )


class SimCLREncoder(nn.Module):
    """Backbone + MLP projector for contrastive pre-training."""
    def __init__(self, feature_dim=128):
        super().__init__()
        self.backbone = build_backbone()
        self.projector = nn.Sequential(
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Linear(128, feature_dim)
        )
    def forward(self, x):
        return self.projector(self.backbone(x))


class Classifier(nn.Module):
    """Backbone + classification head for supervised fine-tuning / scratch training."""
    def __init__(self, backbone=None, num_classes=5):
        super().__init__()
        self.backbone = backbone if backbone is not None else build_backbone()
        for p in self.backbone.parameters():
            p.requires_grad = True
        self.clf = nn.Sequential(
            nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
    def forward(self, x):
        return self.clf(self.backbone(x))
