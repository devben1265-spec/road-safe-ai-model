"""RoadNet: a small U-Net (about 0.5M parameters) trained from random weights, no pretrained backbone."""
import torch, torch.nn as nn, torch.nn.functional as F


def block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
        nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


class RoadNet(nn.Module):
    """Input: Bx3xSxS float RGB in 0..1. Output: Bx1xSxS pothole logits (apply sigmoid for probability)."""

    def __init__(self, c=(16, 32, 64, 128)):
        super().__init__()
        self.e = nn.ModuleList([block(3, c[0]), block(c[0], c[1]), block(c[1], c[2])])
        self.mid = block(c[2], c[3])
        self.up = nn.ModuleList([nn.ConvTranspose2d(c[3], c[2], 2, 2),
                                 nn.ConvTranspose2d(c[2], c[1], 2, 2),
                                 nn.ConvTranspose2d(c[1], c[0], 2, 2)])
        self.d = nn.ModuleList([block(c[2] * 2, c[2]), block(c[1] * 2, c[1]), block(c[0] * 2, c[0])])
        self.out = nn.Conv2d(c[0], 1, 1)

    def forward(self, x):
        skips = []
        for e in self.e:
            x = e(x); skips.append(x); x = F.max_pool2d(x, 2)
        x = self.mid(x)
        for u, d in zip(self.up, self.d):
            x = d(torch.cat([u(x), skips.pop()], 1))
        return self.out(x)


def loss_fn(logits, y):
    """BCE + Dice, which copes with potholes covering only a small part of the image."""
    p = torch.sigmoid(logits)
    inter = (p * y).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
    return F.binary_cross_entropy_with_logits(logits, y) + dice.mean()
