


# scripts/train.py
"""
Supervised training for TrackMania Nations Forever behavioral cloning.

Improvements:
- Class weights in CrossEntropyLoss to fight class imbalance (default ON).
- Optional WeightedRandomSampler for even stronger balancing (--use_sampler).
- Robust augmentations; consistent eval transforms.
- Deterministic split with --seed.
- Saves best checkpoint with label2idx & hyperparams.

Usage (from project root):
    python train.py --data_dir data --models_dir models --epochs 15 --batch 64
"""

import os
import csv
import math
import json
import random
import argparse
from pathlib import Path
from collections import Counter, defaultdict

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as T
import torchvision.models as models
from PIL import Image
from tqdm import tqdm

# -------------------------- CLI --------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Train supervised CNN for TMNF behavioral cloning")
    p.add_argument("--data_dir", default=str(Path(__file__).resolve().parents[1] / "data"), type=str)
    p.add_argument("--models_dir", default=str(Path(__file__).resolve().parents[1] / "models"), type=str)
    p.add_argument("--img_size", default=112, type=int)
    p.add_argument("--batch", default=64, type=int)
    p.add_argument("--epochs", default=12, type=int)
    p.add_argument("--lr", default=1e-4, type=float)
    p.add_argument("--weight_decay", default=1e-5, type=float)
    p.add_argument("--num_workers", default=0, type=int, help="Windows users: 0 is safest")
    p.add_argument("--val_split", default=0.10, type=float)
    p.add_argument("--seed", default=42, type=int)
    p.add_argument("--use_sampler", action="store_true", help="Use WeightedRandomSampler (in addition to class weights)")
    p.add_argument("--save_cm_csv", action="store_true", help="Save confusion matrix as CSV")
    return p.parse_args()

# --------------------- Global config ---------------------
ACTIONS = [
    "straight", "left", "right",
    "accelerate", "brake",
    "left+accelerate", "right+accelerate",
    "left+brake", "right+brake"
]
LABEL2IDX = {a: i for i, a in enumerate(ACTIONS)}

# --------------------- Utilities -------------------------
def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def gather_samples(data_dir: Path):
    """
    Scan all sessions under data_dir, collect (image_path, class_idx).
    """
    samples = []
    for sess in sorted(data_dir.iterdir()):
        if not sess.is_dir():
            continue
        csvp = sess / "labels.csv"
        imgd = sess / "images"
        if not csvp.exists() or not imgd.exists():
            continue
        with open(csvp, newline="") as f:
            reader = csv.DictReader(f)
            for r in reader:
                fn = r.get("filename", "").strip()
                act = r.get("action", "").strip()
                if not fn or act not in LABEL2IDX:
                    continue
                p = sess / fn
                if p.exists():
                    samples.append((str(p), LABEL2IDX[act]))
    return samples

class TMNFDataset(Dataset):
    def __init__(self, samples, img_size=112, train=True):
        self.samples = samples
        self.train = train
        self.img_size = img_size
        if train:
            self.t = T.Compose([
                T.Resize((img_size + 16, img_size + 16)),
                T.RandomResizedCrop(img_size, scale=(0.9, 1.0)),
                T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15, hue=0.02),
                T.RandomRotation(3),
                T.ToTensor(),
            ])
        else:
            self.t = T.Compose([
                T.Resize((img_size + 16, img_size + 16)),
                T.CenterCrop(img_size),
                T.ToTensor(),
            ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        p, y = self.samples[i]
        img = Image.open(p).convert("RGB")
        x = self.t(img)
        return x, y

def make_loaders(samples, batch, num_workers, val_split, img_size, use_sampler, seed):
    """
    Split, create datasets & loaders. Optionally apply WeightedRandomSampler to training loader.
    """
    # stratified-ish split by shuffling + proportion
    random.shuffle(samples)
    n = len(samples)
    n_val = max(1, int(val_split * n))
    val_samples = samples[:n_val]
    train_samples = samples[n_val:]

    train_ds = TMNFDataset(train_samples, img_size, train=True)
    val_ds   = TMNFDataset(val_samples,   img_size, train=False)

    if use_sampler:
        # Build per-sample weights inversely proportional to class frequency
        cls_counts = Counter(y for _, y in train_samples)
        # protect against zero counts (shouldn't happen)
        weights = [1.0 / max(1, cls_counts[y]) for _, y in train_samples]
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
        train_ld = DataLoader(train_ds, batch_size=batch, sampler=sampler, num_workers=num_workers)
    else:
        train_ld = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=num_workers)

    val_ld = DataLoader(val_ds, batch_size=batch, shuffle=False, num_workers=num_workers)

    return train_ld, val_ld, train_samples, val_samples

def compute_class_weights(samples, device):
    counts = Counter(y for _, y in samples)
    # Weight inversely proportional to frequency
    weights = torch.tensor([1.0 / max(1, counts[i]) for i in range(len(ACTIONS))], dtype=torch.float32, device=device)
    # Normalize weights to mean 1.0 (keeps loss magnitude sensible)
    weights = weights * (len(ACTIONS) / weights.sum()).item()
    return weights, counts

def accuracy_and_confusion(model, loader, device):
    """
    Return accuracy and confusion dict (counts per [true][pred]).
    """
    model.eval()
    total, correct = 0, 0
    cm = defaultdict(lambda: defaultdict(int))
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = torch.as_tensor(y, dtype=torch.long, device=device)
            logits = model(x)
            preds = logits.argmax(1)
            correct += (preds == y).sum().item()
            total += y.size(0)
            # confusion
            for yt, yp in zip(y.tolist(), preds.tolist()):
                cm[yt][yp] += 1
    acc = correct / total if total else 0.0
    return acc, cm

def save_confusion_csv(cm, out_csv):
    """
    Save confusion matrix dict -> CSV with headers.
    """
    import csv
    idx2label = {v: k for k, v in LABEL2IDX.items()}
    labels_sorted = list(range(len(ACTIONS)))
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true\\pred"] + [idx2label[i] for i in labels_sorted])
        for i in labels_sorted:
            row = [idx2label[i]] + [cm[i].get(j, 0) for j in labels_sorted]
            w.writerow(row)

# ----------------------- Main train -----------------------
def main():
    args = parse_args()
    set_seed(args.seed)

    data_dir = Path(args.data_dir)
    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] device={device}")

    # Collect samples
    samples = gather_samples(data_dir)
    if not samples:
        raise SystemExit(f"[ERR] No samples found under {data_dir}. Record with recorder first.")

    print(f"[INFO] Total samples: {len(samples)}")
    # Build loaders
    train_ld, val_ld, train_samples, val_samples = make_loaders(
        samples=samples,
        batch=args.batch,
        num_workers=args.num_workers,
        val_split=args.val_split,
        img_size=args.img_size,
        use_sampler=args.use_sampler,
        seed=args.seed,
    )

    # Model
    model = models.resnet18(pretrained=False)  # no downloads
    model.fc = nn.Linear(model.fc.in_features, len(ACTIONS))
    model = model.to(device)

    # Loss: class weights (improves turns/rare combos)
    class_weights, train_counts = compute_class_weights(train_samples, device)
    print("[INFO] Train class counts:", {ACTIONS[k]: v for k, v in train_counts.items()})
    print("[INFO] Class weights:", class_weights.detach().cpu().numpy().round(3).tolist())
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Optional: AMP mixed precision if CUDA
    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))

    best_acc = 0.0
    best_path = models_dir / "best_cloning.pth"
    log_path  = models_dir / "train_log.csv"

    # write header
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_acc"])

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        batches = 0

        pbar = tqdm(train_ld, desc=f"Epoch {epoch}/{args.epochs}")
        for x, y in pbar:
            x = x.to(device)
            y = torch.as_tensor(y, dtype=torch.long, device=device)

            optimizer.zero_grad()

            # AMP forward/backward
            with torch.cuda.amp.autocast(enabled=(device == "cuda")):
                logits = model(x)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            batches += 1
            pbar.set_postfix({"loss": f"{running_loss / batches:.4f}"})

        # Validation
        val_acc, cm = accuracy_and_confusion(model, val_ld, device)
        print(f"[VAL] acc={val_acc:.4f}")

        # Log
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, running_loss / max(1, batches), val_acc])

        # Save best
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                "model_state": model.state_dict(),
                "label2idx": LABEL2IDX,
                "actions": ACTIONS,
                "img_size": args.img_size,
                "val_acc": best_acc,
                "hparams": {
                    "batch": args.batch, "epochs": args.epochs, "lr": args.lr,
                    "weight_decay": args.weight_decay, "use_sampler": args.use_sampler,
                    "val_split": args.val_split, "seed": args.seed
                }
            }, best_path)
            print(f"[SAVE] Best -> {best_path} (acc={best_acc:.4f})")

            # Optional: save confusion matrix CSV
            if args.save_cm_csv:
                save_confusion_csv(cm, models_dir / "confusion_matrix.csv")
                print(f"[SAVE] Confusion matrix -> {models_dir / 'confusion_matrix.csv'}")

    print(f"[DONE] Best val acc: {best_acc:.4f}")

if __name__ == "__main__":
    main()
