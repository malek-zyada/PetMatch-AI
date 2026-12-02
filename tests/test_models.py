import numpy as np
import torch
from PIL import Image

from src.explain import GradCAM, overlay_cam
from src.model import build_classifier
from src.segmentation import SEG_SIZE, build_segmenter, cutout, overlay_mask


def test_classifier_output_shape():
    model = build_classifier("resnet18", 37, pretrained=False).eval()
    assert model(torch.randn(2, 3, 224, 224)).shape == (2, 37)


def test_gradcam_range_and_shape():
    model = build_classifier("resnet18", 37, pretrained=False).eval()
    cam, idx, probs = GradCAM(model, model.layer4[-1])(torch.randn(1, 3, 224, 224))
    assert cam.shape == (224, 224)
    assert 0.0 <= cam.min() and cam.max() <= 1.0
    assert 0 <= idx < 37
    assert abs(float(probs.sum()) - 1.0) < 1e-4


def test_overlay_cam_keeps_size():
    img = Image.new("RGB", (300, 200))
    assert overlay_cam(img, np.random.rand(224, 224)).size == (300, 200)


def test_segmenter_output_shape():
    model = build_segmenter(pretrained_backbone=False).eval()
    out = model(torch.randn(1, 3, SEG_SIZE, SEG_SIZE))["out"]
    assert out.shape == (1, 3, SEG_SIZE, SEG_SIZE)


def test_cutout_and_overlay():
    img = Image.new("RGB", (40, 30), (10, 200, 10))
    mask = np.ones((30, 40), dtype=np.uint8)     # all background
    mask[10:20, 10:20] = 0                       # a "pet" square
    rgba = cutout(img, mask)
    assert rgba.mode == "RGBA"
    assert rgba.getpixel((15, 15))[3] == 255 and rgba.getpixel((0, 0))[3] == 0
    assert overlay_mask(img, mask).size == (40, 30)
