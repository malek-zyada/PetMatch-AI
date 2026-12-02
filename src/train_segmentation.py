
import argparse

import torch
import torch.nn as nn

from src.segmentation import build_segmenter, get_seg_loaders
from src.utils import DATA_DIR, MODELS_DIR, SEGMENTER_PATH, get_device

N_CLASSES = 3
NAMES = ["pet", "background", "border"]


def confusion(pred, target):
    idx = target.flatten() * N_CLASSES + pred.flatten()
    return torch.bincount(idx, minlength=N_CLASSES ** 2).reshape(N_CLASSES, N_CLASSES).cpu()


def iou_from_confusion(cm):
    cm = cm.double()
    return cm.diag() / (cm.sum(0) + cm.sum(1) - cm.diag()).clamp(min=1)


def run_epoch(model, loader, criterion, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total, n = 0.0, 0
    cm = torch.zeros(N_CLASSES, N_CLASSES, dtype=torch.long)
    with torch.set_grad_enabled(train):
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            out = model(images)["out"]
            loss = criterion(out, masks)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item() * images.size(0)
            n += images.size(0)
            cm += confusion(out.argmax(1), masks)
    return total / n, iou_from_confusion(cm)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()

    device = get_device()
    print(f"Device: {device}")
    train_loader, val_loader, test_loader = get_seg_loaders(
        DATA_DIR, args.batch_size, num_workers=args.workers)

    model = build_segmenter().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    MODELS_DIR.mkdir(exist_ok=True)

    best = 0.0
    for epoch in range(1, args.epochs + 1):
        tr_loss, _ = run_epoch(model, train_loader, criterion, device, optimizer)
        va_loss, iou = run_epoch(model, val_loader, criterion, device)
        scheduler.step()
        miou = iou.mean().item()
        detail = " ".join(f"{n}={v:.3f}" for n, v in zip(NAMES, iou.tolist()))
        print(f"epoch {epoch:02d} | train loss {tr_loss:.3f} | val loss {va_loss:.3f} "
              f"| val mIoU {miou:.3f} ({detail})")
        if miou > best:
            best = miou
            torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                        "miou": miou}, SEGMENTER_PATH)
            print(f"   saved best model -> {SEGMENTER_PATH}")

    # Final score on the untouched test split, using the best checkpoint
    model.load_state_dict(torch.load(SEGMENTER_PATH, map_location=device)["state_dict"])
    _, iou = run_epoch(model, test_loader, criterion, device)
    print(f"TEST mIoU {iou.mean():.3f}  " +
          " ".join(f"{n}={v:.3f}" for n, v in zip(NAMES, iou.tolist())))


if __name__ == "__main__":
    main()
