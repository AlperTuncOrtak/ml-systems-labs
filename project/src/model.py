import torch.nn as nn


def conv_block(c_in, c_out):
    return [nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU()]


class ProjectCNN(nn.Module):
    """VGG-style CNN from the proposal: 1,676,650 parameters, ~40 MFLOPs per image,
    about 6.7 MB in float32 (over the 5 MB budget before quantisation)."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            *conv_block(1, 32), *conv_block(32, 32), nn.MaxPool2d(2),     # 32 x 14 x 14
            *conv_block(32, 64), *conv_block(64, 64), nn.MaxPool2d(2),    # 64 x 7 x 7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.3),
            nn.Linear(64 * 7 * 7, 512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


FLOPS = 2 * (28 * 28 * 9 * 1 * 32 + 28 * 28 * 9 * 32 * 32 + 14 * 14 * 9 * 32 * 64
             + 14 * 14 * 9 * 64 * 64 + 3136 * 512 + 512 * 10)
