
import random

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import OxfordIIITPet
from torchvision.models import MobileNet_V3_Large_Weights
from torchvision.models.segmentation import lraspp_mobilenet_v3_large
from torchvision.transforms import InterpolationMode

from src.data import IMAGENET_MEAN, IMAGENET_STD

SEG_SIZE = 256
PET, BACKGROUND, BORDER = 0, 1, 2


class SegTransform:

    def __init__(self, train: bool):
        self.train = train

    def __call__(self, img, mask):
        img = TF.resize(img, [SEG_SIZE, SEG_SIZE])
        mask = TF.resize(mask, [SEG_SIZE, SEG_SIZE], interpolation=InterpolationMode.NEAREST)
        if self.train and random.random() < 0.5:
            img, mask = TF.hflip(img), TF.hflip(mask)
        img = TF.normalize(TF.to_tensor(img), IMAGENET_MEAN, IMAGENET_STD)
        mask = torch.from_numpy(np.array(mask)).long() - 1   # trimap 1,2,3 -> 0,1,2
        return img, mask.clamp(0, 2)


def get_seg_loaders(data_dir, batch_size=16, val_fraction=0.2, num_workers=2, seed=42):
    def make(split, train):
        return OxfordIIITPet(data_dir, split=split, target_types="segmentation",
                             transforms=SegTransform(train), download=True)

    train_full, val_full, test_set = make("trainval", True), make("trainval", False), make("test", False)
    n = len(train_full)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    n_val = int(n * val_fraction)
    train_set, val_set = Subset(train_full, perm[n_val:]), Subset(val_full, perm[:n_val])

    kw = dict(batch_size=batch_size, num_workers=num_workers)
    return (DataLoader(train_set, shuffle=True, **kw),
            DataLoader(val_set, **kw),
            DataLoader(test_set, **kw))


def build_segmenter(pretrained_backbone=True):
    weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained_backbone else None
    return lraspp_mobilenet_v3_large(weights=None, weights_backbone=weights, num_classes=3)


def load_segmenter(path, device):
    model = build_segmenter(pretrained_backbone=False)
    model.load_state_dict(torch.load(path, map_location=device)["state_dict"])
    return model.to(device).eval()


@torch.no_grad()
def predict_mask(model, pil_img, device):
    x = TF.resize(pil_img.convert("RGB"), [SEG_SIZE, SEG_SIZE])
    x = TF.normalize(TF.to_tensor(x), IMAGENET_MEAN, IMAGENET_STD).unsqueeze(0).to(device)
    pred = model(x)["out"].argmax(1)[0].cpu().numpy().astype(np.uint8)
    mask = Image.fromarray(pred).resize(pil_img.size, Image.Resampling.NEAREST)
    return np.array(mask)


def overlay_mask(pil_img, mask, alpha=0.5):
    base = np.array(pil_img.convert("RGB"))
    colors = np.array([[255, 0, 0], [0, 0, 0], [255, 255, 0]], dtype=np.uint8)
    blended = (base * (1 - alpha) + colors[mask] * alpha).astype(np.uint8)
    out = base.copy()
    fg = mask != BACKGROUND
    out[fg] = blended[fg]
    return Image.fromarray(out)


def cutout(pil_img, mask):
    """RGBA image with the background made transparent."""
    rgba = pil_img.convert("RGBA")
    rgba.putalpha(Image.fromarray(((mask != BACKGROUND) * 255).astype(np.uint8)))
    return rgba
