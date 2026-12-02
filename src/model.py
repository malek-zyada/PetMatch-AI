import torch
import torch.nn as nn
from torchvision import models


def build_classifier(arch="resnet18", num_classes=37, pretrained=True):
    model = getattr(models, arch)(weights="DEFAULT" if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def set_backbone_trainable(model, trainable: bool):
    for name, p in model.named_parameters():
        if not name.startswith("fc."):
            p.requires_grad = trainable


def load_classifier(path, device):
    ckpt = torch.load(path, map_location=device)
    model = build_classifier(ckpt["arch"], len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt["classes"]
