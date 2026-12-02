import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.data import get_transforms


class GradCAM:

    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(self._save_activation)

    def _save_activation(self, module, inputs, output):
        self.activations = output.detach()
        if output.requires_grad:
            output.register_hook(self._save_gradient)

    def _save_gradient(self, grad):
        self.gradients = grad.detach()

    def __call__(self, x, class_idx=None):
        self.model.eval()
        self.model.zero_grad()
        with torch.enable_grad():
            logits = self.model(x)
            probs = F.softmax(logits, dim=1)[0].detach().cpu()
            if class_idx is None:
                class_idx = int(logits.argmax(dim=1))
            logits[0, class_idx].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.cpu().numpy(), class_idx, probs


def preprocess(pil_img):
    return get_transforms(train=False)(pil_img.convert("RGB"))


def overlay_cam(pil_img, cam, alpha=0.5):
    """Blend a jet heatmap on the image. Red = most important regions."""
    heat = (matplotlib.colormaps["jet"](cam)[..., :3] * 255).astype(np.uint8)
    heat = Image.fromarray(heat).resize(pil_img.size)
    return Image.blend(pil_img.convert("RGB"), heat, alpha)
