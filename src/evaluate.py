import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data import get_dataloaders
from src.model import load_classifier
from src.utils import CLASSIFIER_PATH, DATA_DIR, OUTPUTS_DIR, get_device


@torch.no_grad()
def main():
    device = get_device()
    model, classes = load_classifier(CLASSIFIER_PATH, device)
    _, _, test_loader, _ = get_dataloaders(DATA_DIR)

    preds, labels = [], []
    for images, y in test_loader:
        preds.append(model(images.to(device)).argmax(1).cpu())
        labels.append(y)
    preds = torch.cat(preds).numpy()
    labels = torch.cat(labels).numpy()

    n = len(classes)
    print(f"Test accuracy: {(preds == labels).mean():.4f}  ({len(labels)} images)")

    cm = np.zeros((n, n), dtype=int)
    np.add.at(cm, (labels, preds), 1)

    per_class = cm.diagonal() / cm.sum(1)
    print("\nWorst breeds:")
    for i in np.argsort(per_class)[:5]:
        print(f"  {classes[i]:<28} {per_class[i]:.2f}")

    off = cm.copy()
    np.fill_diagonal(off, 0)
    print("\nMost confused pairs (true -> predicted):")
    for flat in np.argsort(off, axis=None)[::-1][:8]:
        t, p = divmod(flat, n)
        print(f"  {classes[t]:<24} -> {classes[p]:<24} x{off[t, p]}")

    OUTPUTS_DIR.mkdir(exist_ok=True)
    plt.figure(figsize=(11, 10))
    plt.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues")
    plt.xticks(range(n), classes, rotation=90, fontsize=6)
    plt.yticks(range(n), classes, fontsize=6)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Normalized confusion matrix (test)")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "confusion_matrix.png", dpi=150)
    print(f"\nSaved {OUTPUTS_DIR / 'confusion_matrix.png'}")


if __name__ == "__main__":
    main()
