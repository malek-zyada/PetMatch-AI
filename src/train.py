import argparse

import torch
import torch.nn as nn

from src.data import get_dataloaders
from src.model import build_classifier, set_backbone_trainable
from src.utils import CLASSIFIER_PATH, DATA_DIR, MODELS_DIR, get_device


def run_epoch(model, loader, criterion, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total_loss = correct = n = 0
    with torch.set_grad_enabled(train):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * images.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            n += images.size(0)
    return total_loss / n, correct / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", default="resnet18", help="resnet18, resnet34, resnet50...")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--freeze-epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3, help="head learning rate")
    p.add_argument("--finetune-lr", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()

    device = get_device()
    print(f"Device: {device}")
    train_loader, val_loader, _, classes = get_dataloaders(
        DATA_DIR, args.batch_size, num_workers=args.workers)

    model = build_classifier(args.arch, len(classes)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    MODELS_DIR.mkdir(exist_ok=True)

    best_acc, optimizer, scheduler = 0.0, None, None
    for epoch in range(1, args.epochs + 1):
        if epoch == 1 or epoch == args.freeze_epochs + 1:
            finetune = epoch > args.freeze_epochs
            set_backbone_trainable(model, finetune)
            lr = args.finetune_lr if finetune else args.lr
            params = [q for q in model.parameters() if q.requires_grad]
            optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
            scheduler = None
            if finetune:
                remaining = args.epochs - epoch + 1
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=remaining)
            print(f"-- {'fine-tuning all layers' if finetune else 'training head only'} (lr={lr})")

        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, criterion, device)
        if scheduler:
            scheduler.step()
        print(f"epoch {epoch:02d} | train loss {tr_loss:.3f} acc {tr_acc:.3f} "
              f"| val loss {va_loss:.3f} acc {va_acc:.3f}")

        if va_acc > best_acc:
            best_acc = va_acc
            torch.save({
                "arch": args.arch,
                "classes": classes,
                "val_acc": va_acc,
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            }, CLASSIFIER_PATH)
            print(f"   saved best model ({va_acc:.3f}) -> {CLASSIFIER_PATH}")

    print(f"Done. Best val accuracy: {best_acc:.3f}")


if __name__ == "__main__":
    main()
