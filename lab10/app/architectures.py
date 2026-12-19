"""Model definitions used by the service. They are copies of lab07/src/common.py (CNN) and
project/src/model.py (ProjectCNN), so the service does not import training code."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Lab07CNN(nn.Module):
    def __init__(self, channels=(32, 64, 128), hidden=144):
        super().__init__()
        c1, c2, c3 = channels
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.conv3 = nn.Conv2d(c2, c3, 3, padding=1)
        self.fc1 = nn.Linear(c3 * 7 * 7, hidden)
        self.fc2 = nn.Linear(hidden, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = F.max_pool2d(F.relu(self.conv3(x)), 2)
        return self.fc2(F.relu(self.fc1(x.flatten(1))))


def _conv_block(c_in, c_out):
    return [nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU()]


class ProjectCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            *_conv_block(1, 32), *_conv_block(32, 32), nn.MaxPool2d(2),
            *_conv_block(32, 64), *_conv_block(64, 64), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.3),
            nn.Linear(64 * 7 * 7, 512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(arch, path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if arch == "lab07_cnn":              # {"channels", "hidden", "state_dict"}
        model = Lab07CNN(ckpt["channels"], ckpt["hidden"])
        model.load_state_dict(ckpt["state_dict"])
    elif arch == "project_cnn":          # plain state_dict
        model = ProjectCNN()
        model.load_state_dict(ckpt)
    else:
        raise ValueError(f"unknown architecture {arch!r}")
    return model.eval()
