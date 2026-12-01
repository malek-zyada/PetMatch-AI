import torch
from PIL import Image

from src.data import IMAGE_SIZE, get_transforms


def test_transform_output_shape():
    img = Image.new("RGB", (500, 375), color=(120, 80, 40))
    for train in (True, False):
        out = get_transforms(train)(img)
        assert isinstance(out, torch.Tensor)
        assert out.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
