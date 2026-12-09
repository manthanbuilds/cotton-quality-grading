"""PyTorch models: an image CNN and a fusion network (image + HVI)."""
import torch
from torch import nn


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(),
        nn.MaxPool2d(2),
    )


class ImageEncoder(nn.Module):
    """Small CNN: 4 conv blocks -> global average pooling -> embedding."""

    def __init__(self, emb: int = 64):
        super().__init__()
        self.conv = nn.Sequential(conv_block(3, 16), conv_block(16, 32),
                                  conv_block(32, 64), conv_block(64, 64))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Linear(64, emb), nn.ReLU(), nn.Dropout(0.3))

    def forward(self, x):
        return self.fc(self.pool(self.conv(x)).flatten(1))


class ImageCNN(nn.Module):
    """Image only -> grade logits."""

    def __init__(self, n_classes: int = 4, emb: int = 64):
        super().__init__()
        self.encoder = ImageEncoder(emb)
        self.head = nn.Linear(emb, n_classes)

    def forward(self, img):
        return self.head(self.encoder(img))


class FusionNet(nn.Module):
    """Image embedding + HVI embedding -> concatenate -> grade logits."""

    def __init__(self, n_tab: int, n_classes: int = 4, emb: int = 64):
        super().__init__()
        self.encoder = ImageEncoder(emb)
        self.tab = nn.Sequential(nn.Linear(n_tab, 32), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(32, 32), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(emb + 32, 64), nn.ReLU(), nn.Dropout(0.3),
                                  nn.Linear(64, n_classes))

    def forward(self, img, tab):
        return self.head(torch.cat([self.encoder(img), self.tab(tab)], dim=1))
