# train.py
import os, csv, random
from pathlib import Path
from PIL import Image
import torch, torch.nn as nn, torch.optim as optim
import torchvision.transforms as T, torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

DATA_DIR = Path("data")              # reads all sessions under data/*
MODELS_DIR = Path("models"); MODELS_DIR.mkdir(exist_ok=True)
IMG_SIZE = 112
BATCH = 64
EPOCHS = 12
LR = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ACTIONS = [
    "straight","left","right","accelerate","brake",
    "left+accelerate","right+accelerate","left+brake","right+brake"
]
LABEL2IDX = {a:i for i,a in enumerate(ACTIONS)}

def gather_samples():
    samples = []
    for sess in DATA_DIR.iterdir():
        if not sess.is_dir(): continue
        csvp = sess / "labels.csv"
        imgd = sess / "images"
        if not csvp.exists() or not imgd.exists(): continue
        with open(csvp, newline="") as f:
            for row in csv.DictReader(f):
                p = sess / row["filename"]
                a = row["action"]
                if p.exists() and a in LABEL2IDX:
                    samples.append((str(p), LABEL2IDX[a]))
    return samples

class TMNFDataset(Dataset):
    def __init__(self, samples, train=True):
        self.samples = samples
        self.t = (T.Compose([
                T.Resize((128,128)),
                T.RandomResizedCrop(IMG_SIZE, scale=(0.9,1.0)),
                T.ColorJitter(0.2,0.2,0.1,0.02),
                T.ToTensor()
            ]) if train else
            T.Compose([
                T.Resize((128,128)),
                T.CenterCrop(IMG_SIZE),
                T.ToTensor()
            ]))
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        p, y = self.samples[i]
        img = Image.open(p).convert("RGB")
        return self.t(img), y

if __name__ == "__main__":
    samples = gather_samples()
    if not samples:
        raise SystemExit("No samples found. Record data first with recorder.py.")
    random.shuffle(samples)
    split = int(0.9*len(samples))
    train_s, val_s = samples[:split], samples[split:]
    train_ds, val_ds = TMNFDataset(train_s, True), TMNFDataset(val_s, False)
    train_ld = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0)
    val_ld = DataLoader(val_ds, batch_size=BATCH, shuffle=False, num_workers=0)

    model = models.resnet18(pretrained=False)   # pretrained=False to avoid downloads
    model.fc = nn.Linear(model.fc.in_features, len(ACTIONS))
    model = model.to(DEVICE)

    crit = nn.CrossEntropyLoss()
    opt = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)

    best = 0.0
    for e in range(EPOCHS):
        model.train(); run_loss = 0.0
        for x, y in tqdm(train_ld, desc=f"Epoch {e+1}/{EPOCHS}"):
            x, y = x.to(DEVICE), torch.tensor(y, dtype=torch.long, device=DEVICE)
            opt.zero_grad()
            logits = model(x)
            loss = crit(logits, y)
            loss.backward()
            opt.step()
            run_loss += loss.item()
        # val
        model.eval(); tot=0; cor=0
        with torch.no_grad():
            for x, y in val_ld:
                x, y = x.to(DEVICE), torch.tensor(y, dtype=torch.long, device=DEVICE)
                pred = model(x).argmax(1)
                tot += y.size(0); cor += (pred==y).sum().item()
        acc = cor / tot if tot else 0.0
        print(f"Val acc: {acc:.4f}")
        if acc > best:
            best = acc
            torch.save({"model_state": model.state_dict(), "actions": ACTIONS}, MODELS_DIR/"best_cloning.pth")
            print("Saved:", MODELS_DIR/"best_cloning.pth")
    print("Best val acc:", best)
