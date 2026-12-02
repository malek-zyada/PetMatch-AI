import argparse

import matplotlib.pyplot as plt
from PIL import Image

from src.explain import GradCAM, overlay_cam, preprocess
from src.model import load_classifier
from src.segmentation import cutout, load_segmenter, overlay_mask, predict_mask
from src.similarity import SimilaritySearch
from src.utils import (CLASSIFIER_PATH, DATA_DIR, INDEX_PATH, OUTPUTS_DIR,
                       SEGMENTER_PATH, get_device)


class PetAnalyzer:

    def __init__(self, device=None, data_dir=DATA_DIR):
        self.device = device or get_device()
        self.classifier, self.classes = load_classifier(CLASSIFIER_PATH, self.device)
        self.gradcam = GradCAM(self.classifier, self.classifier.layer4[-1])
        self.segmenter = (load_segmenter(SEGMENTER_PATH, self.device)
                          if SEGMENTER_PATH.exists() else None)
        self.search = (SimilaritySearch(index_path=INDEX_PATH, data_dir=data_dir, device=self.device)
                       if INDEX_PATH.exists() else None)

    def analyze(self, image, k=5):
        img = image.convert("RGB")
        x = preprocess(img).unsqueeze(0).to(self.device)
        cam, idx, probs = self.gradcam(x)

        values, indices = probs.topk(3)
        result = {
            "breed": self.classes[idx],
            "top3": {self.classes[i]: float(v) for v, i in zip(values, indices)},
            "gradcam": overlay_cam(img, cam),
        }
        if self.segmenter is not None:
            mask = predict_mask(self.segmenter, img, self.device)
            result["mask_overlay"] = overlay_mask(img, mask)
            result["cutout"] = cutout(img, mask)
        if self.search is not None:
            result["similar"] = self.search.query(img, k=k)
        return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("image")
    p.add_argument("-k", type=int, default=5)
    args = p.parse_args()

    img = Image.open(args.image).convert("RGB")
    r = PetAnalyzer().analyze(img, k=args.k)
    for name, prob in r["top3"].items():
        print(f"{prob:6.1%}  {name}")

    sims = r.get("similar", [])
    ncols = max(4, len(sims))
    fig, axes = plt.subplots(2, ncols, figsize=(3 * ncols, 6.5))
    for ax in axes.flat:
        ax.axis("off")
    panels = [("Input", img), (f"Grad-CAM: {r['breed']}", r["gradcam"])]
    if "mask_overlay" in r:
        panels += [("Segmentation", r["mask_overlay"]), ("Cut-out", r["cutout"])]
    for ax, (title, im) in zip(axes[0], panels):
        ax.imshow(im)
        ax.set_title(title, fontsize=10)
    for ax, s in zip(axes[1], sims):
        ax.imshow(Image.open(s["path"]))
        ax.set_title(f"{s['breed']}\n{s['score']:.2f}", fontsize=9)
    plt.tight_layout()
    OUTPUTS_DIR.mkdir(exist_ok=True)
    out = OUTPUTS_DIR / "result.png"
    plt.savefig(out, dpi=130)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
