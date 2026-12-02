from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"

CLASSIFIER_PATH = MODELS_DIR / "classifier.pt"
SEGMENTER_PATH = MODELS_DIR / "segmenter.pt"
INDEX_PATH = MODELS_DIR / "index.npz"


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
