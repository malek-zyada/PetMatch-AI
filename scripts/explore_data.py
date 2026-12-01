"""Day 2: download the Oxford-IIIT Pet Dataset and explore it."""
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
from torchvision.datasets import OxfordIIITPet

DATA_DIR = Path("data")
OUT_DIR = Path("outputs")
OUT_DIR.mkdir(exist_ok=True)


def main():
    train = OxfordIIITPet(DATA_DIR, split="trainval", target_types="category", download=True)
    test = OxfordIIITPet(DATA_DIR, split="test", target_types="category", download=True)

    print(f"trainval images: {len(train)}")
    print(f"test images:     {len(test)}")
    print(f"number of classes: {len(train.classes)}")

    # Images per class (labels are stored in _labels, no need to load images)
    counts = Counter(train._labels)
    print("\nImages per class (trainval):")
    for idx, name in enumerate(train.classes):
        print(f"  {name:<28} {counts[idx]}")

    # Bar chart of class balance
    plt.figure(figsize=(12, 5))
    plt.bar(range(len(train.classes)), [counts[i] for i in range(len(train.classes))])
    plt.xticks(range(len(train.classes)), train.classes, rotation=90, fontsize=7)
    plt.title("Images per breed (trainval)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "class_distribution.png", dpi=150)
    plt.close()

    # Grid of sample images
    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    for ax, i in zip(axes.flat, range(12)):
        img, label = train[i * 25]
        ax.imshow(img)
        ax.set_title(train.classes[label], fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "samples.png", dpi=150)
    plt.close()

    # Image sizes vary, which is why we resize in Day 3
    sizes = [train[i][0].size for i in range(0, len(train), 50)]
    print(f"\nExample image sizes (varied): {sizes[:5]}")
    print(f"Saved plots to {OUT_DIR}/")


if __name__ == "__main__":
    main()
