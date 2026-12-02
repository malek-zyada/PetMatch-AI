
import argparse
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import OxfordIIITPet

from src.data import get_transforms
from src.model import load_classifier
from src.utils import CLASSIFIER_PATH, DATA_DIR, INDEX_PATH, MODELS_DIR, get_device


class _Gallery(Dataset):
    def __init__(self, paths, transform):
        self.paths, self.transform = paths, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.transform(Image.open(self.paths[i]).convert("RGB"))


def build_index(model_path=CLASSIFIER_PATH, index_path=INDEX_PATH, data_dir=DATA_DIR,
                batch_size=64, num_workers=2):
    device = get_device()
    model, classes = load_classifier(model_path, device)
    model.fc = nn.Identity()          # output the pooled features (512-d for resnet18)

    paths, labels, splits = [], [], []
    for split_id, split in enumerate(["trainval", "test"]):
        ds = OxfordIIITPet(data_dir, split=split, target_types="category", download=True)
        paths += [Path(os.path.relpath(p, data_dir)).as_posix() for p in ds._images]
        labels += list(ds._labels)
        splits += [split_id] * len(ds._labels)

    loader = DataLoader(_Gallery([Path(data_dir) / p for p in paths], get_transforms(False)),
                        batch_size=batch_size, num_workers=num_workers)
    feats = []
    with torch.no_grad():
        for x in loader:
            feats.append(F.normalize(model(x.to(device)), dim=1).cpu())
    emb = torch.cat(feats).numpy().astype("float32")

    MODELS_DIR.mkdir(exist_ok=True)
    np.savez(index_path, embeddings=emb, paths=np.array(paths), labels=np.array(labels),
             splits=np.array(splits), classes=np.array(classes))
    print(f"Indexed {len(paths)} images, embedding size {emb.shape[1]} -> {index_path}")


class SimilaritySearch:
    def __init__(self, model_path=CLASSIFIER_PATH, index_path=INDEX_PATH,
                 data_dir=DATA_DIR, device=None):
        self.device = device or get_device()
        self.model, _ = load_classifier(model_path, self.device)
        self.model.fc = nn.Identity()
        data = np.load(index_path)
        self.emb = data["embeddings"]
        self.paths = data["paths"]
        self.labels = data["labels"]
        self.classes = [str(c) for c in data["classes"]]
        self.data_dir = Path(data_dir)
        self.transform = get_transforms(False)

    @torch.no_grad()
    def embed(self, pil_img):
        x = self.transform(pil_img.convert("RGB")).unsqueeze(0).to(self.device)
        return F.normalize(self.model(x), dim=1)[0].cpu().numpy()

    def query(self, pil_img, k=5, skip_identical=True):
        """Top-k most similar gallery images (cosine similarity).

        skip_identical drops exact matches, so querying with a dataset image
        returns *other* pets instead of itself.
        """
        sims = self.emb @ self.embed(pil_img)
        results = []
        for i in np.argsort(-sims):
            if skip_identical and sims[i] > 0.9999:
                continue
            results.append({"path": str(self.data_dir / self.paths[i]),
                            "breed": self.classes[self.labels[i]],
                            "score": float(sims[i])})
            if len(results) == k:
                break
        return results


def evaluate_retrieval(index_path=INDEX_PATH, k=5):
    """Queries = test images, gallery = trainval images. Metric: same-breed precision@k."""
    d = np.load(index_path)
    emb, labels, splits = d["embeddings"], d["labels"], d["splits"]
    g, q = splits == 0, splits == 1
    sims = emb[q] @ emb[g].T
    top = np.argsort(-sims, axis=1)[:, :k]
    hits = labels[g][top] == labels[q][:, None]
    print(f"Precision@1: {hits[:, 0].mean():.3f}")
    print(f"Precision@{k}: {hits.mean():.3f}   ({q.sum()} queries, {g.sum()} gallery images)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["build", "eval", "query"])
    p.add_argument("image", nargs="?")
    p.add_argument("-k", type=int, default=5)
    args = p.parse_args()

    if args.command == "build":
        build_index()
    elif args.command == "eval":
        evaluate_retrieval(k=args.k)
    else:
        if not args.image:
            p.error("query needs an image path")
        for r in SimilaritySearch().query(Image.open(args.image), k=args.k):
            print(f"{r['score']:.3f}  {r['breed']:<26} {r['path']}")


if __name__ == "__main__":
    main()
