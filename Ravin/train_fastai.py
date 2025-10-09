# train_fastai.py — filename-label version (optimized, GPU-safe, export-safe)
from pathlib import Path
import re, argparse, os
import numpy as np
import pandas as pd
import torch

from fastai.vision.all import (
    DataBlock, ImageBlock, CategoryBlock, RandomSplitter, ColReader,
    Resize, ResizeMethod, PadMode, aug_transforms, Normalize, imagenet_stats,
    vision_learner, accuracy, CrossEntropyLossFlat,
    EarlyStoppingCallback, SaveModelCallback,
    ClassificationInterpretation
)
from fastai.callback.tracker import TrackerCallback
from torch.utils.data import WeightedRandomSampler

# ---------- Labels ----------
# Filenames like:  1758892071767__label-accelerate__keys-U.jpg
ACTIONS = [
    'straight','left','right','accelerate','brake',
    'left+accelerate','right+accelerate','left+brake','right+brake'
]
ACTION_SET = set(ACTIONS)
PAT = re.compile(r'__label-([A-Za-z+\-]+)__(?:|[^/]*)$', re.IGNORECASE)

# ---------- CLI ----------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_root', type=str, default='data')
    p.add_argument('--models_dir', type=str, default='models')
    p.add_argument('--arch', type=str, default='resnet34',
                   choices=['resnet18','resnet34','resnet50'])
    p.add_argument('--img', type=int, default=192, help='final training image size')
    p.add_argument('--img_warmup', type=int, default=128, help='progressive warmup size (set equal to --img to disable)')
    p.add_argument('--bs', type=int, default=128)
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--sampler', action='store_true', help='use class-balanced WeightedRandomSampler')
    p.add_argument('--patience', type=int, default=4, help='early stopping patience (epochs)')
    p.add_argument('--num_workers', type=int, default=max(1, (os.cpu_count() or 2)-1))
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--require_gpu', action='store_true', help='exit if CUDA is not available')
    return p.parse_args()

# ---------- GPU report / speed hints ----------
def gpu_report(require_gpu: bool):
    if torch.cuda.is_available():
        print(f"[GPU] Using: {torch.cuda.get_device_name(0)}")
        try:
            torch.set_float32_matmul_precision('medium')
            torch.backends.cudnn.benchmark = True
        except Exception:
            pass
    else:
        if require_gpu:
            raise SystemExit("[ERROR] CUDA not available. Install a CUDA-enabled PyTorch build (cu121 or cu118).")
        print("[WARN] CUDA not available -> running on CPU")

# ---------- Data utils ----------
def label_from_name(p:Path) -> str:
    m = PAT.search(p.name)
    if not m: 
        return None
    lab = m.group(1).lower()
    return lab if lab in ACTION_SET else None

def scan_df(root:Path) -> pd.DataFrame:
    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    files = [p for p in root.rglob('*') if p.suffix.lower() in exts]
    rows, bad = [], 0
    for f in files:
        lab = label_from_name(f)
        if lab is None:
            bad += 1
            continue
        rows.append((f, lab))
    if not rows:
        raise SystemExit(f'No labeled images under {root}. Filenames must contain "__label-<label>__".')
    if bad:
        print(f"[WARN] Skipped {bad} files without a valid __label-...__ tag or unknown class.")
    return pd.DataFrame(rows, columns=['path','label'])

def print_class_counts(df:pd.DataFrame):
    counts = df['label'].value_counts().reindex(ACTIONS, fill_value=0)
    print('[INFO] Class distribution:')
    for a, c in counts.items():
        print(f'  {a:18s} : {c}')

def make_dls(df:pd.DataFrame, img_sz:int, bs:int, num_workers:int, sampler:bool):
    dblock = DataBlock(
        blocks=(ImageBlock, CategoryBlock(vocab=ACTIONS)),
        get_x=ColReader('path'),
        get_y=ColReader('label'),
        splitter=RandomSplitter(valid_pct=0.1, seed=42),
        item_tfms=Resize(img_sz, method=ResizeMethod.Pad, pad_mode=PadMode.Reflection),
        batch_tfms=[*aug_transforms(do_flip=False, max_rotate=3, max_zoom=1.05, max_warp=0.05, max_lighting=0.2),
                    Normalize.from_stats(*imagenet_stats)]
    )
    dls = dblock.dataloaders(df, bs=bs,
                             num_workers=num_workers,
                             pin_memory=True,
                             persistent_workers=(num_workers > 0))
    if sampler:
        # Weighted sampler on train set
        train_items = dls.train.items  # DataFrame rows
        ys = np.array([ACTIONS.index(train_items.iloc[i]['label']) for i in range(len(train_items))], dtype=np.int64)
        cls_counts = np.bincount(ys, minlength=len(ACTIONS))
        inv = 1.0 / np.maximum(1, cls_counts)
        sample_w = inv[ys]
        w_sampler = WeightedRandomSampler(weights=sample_w, num_samples=len(sample_w), replacement=True)
        dls.train = dls.train.new(shuffle=False, sampler=w_sampler,
                                  drop_last=dls.train.drop_last, bs=bs,
                                  num_workers=num_workers, pin_memory=True,
                                  persistent_workers=(num_workers > 0))
    print('[INFO] fastai vocab (order used by the model):', list(dls.vocab))
    return dls

def get_arch(name:str):
    from fastai.vision.all import resnet18, resnet34, resnet50
    return dict(resnet18=resnet18, resnet34=resnet34, resnet50=resnet50)[name]

# ---------- Train ----------
def train_once(dls, arch_fn, epochs, lr, models_dir:Path, tag:str, patience:int):
    use_cuda = torch.cuda.is_available()
    cbs = [
        EarlyStoppingCallback(monitor='valid_loss', patience=patience),
        SaveModelCallback(monitor='accuracy', fname=f'best_{tag}')
    ]
    if use_cuda:
        from fastai.callback.fp16 import MixedPrecision
        cbs.append(MixedPrecision())

    learn = vision_learner(dls, arch_fn, metrics=accuracy,
                           loss_func=CrossEntropyLossFlat(), cbs=cbs)

    if use_cuda:
        try:
            learn.model = torch.compile(learn.model)
            print('[INFO] torch.compile enabled')
        except Exception:
            pass

    learn.fine_tune(epochs, base_lr=lr)

    # Restore best weights saved by SaveModelCallback
    try:
        learn.load(f'best_{tag}', with_opt=False)
        print(f'[INFO] Restored best weights: best_{tag}')
    except Exception as e:
        print(f'[WARN] Could not reload best weights for {tag}: {e}')

    return learn

# ---------- Main ----------
def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    data_root = Path(args.data_root)
    models_dir = Path(args.models_dir); models_dir.mkdir(parents=True, exist_ok=True)

    gpu_report(args.require_gpu)

    df = scan_df(data_root)
    print_class_counts(df)

    arch_fn = get_arch(args.arch)
    warm = max(32, min(args.img_warmup, args.img))
    final = args.img

    # Stage 1
    dls1 = make_dls(df, warm, args.bs, args.num_workers, sampler=args.sampler)
    learn = train_once(dls1, arch_fn, max(1, args.epochs//3), args.lr, models_dir, tag=f'{args.arch}_warm{warm}', patience=args.patience)

    # Stage 2
    if final != warm:
        dls2 = make_dls(df, final, args.bs, args.num_workers, sampler=args.sampler)
        learn.dls = dls2
        learn.fine_tune(args.epochs, base_lr=args.lr)
        try:
            learn.load(f'best_{args.arch}_warm{warm}', with_opt=False)  # optional warm-start
        except Exception:
            pass

    # Export (ensure nothing unpickleable is attached)
    export_path = models_dir / 'fastai_cloning.pkl'
    try:
        # Detach tracker callbacks BEFORE export to keep the object lean
        learn.remove_cbs(TrackerCallback)
    except Exception:
        pass
    learn.export(export_path)
    print(f'[SAVE] Exported fastai learner to {export_path}')

    # Final validation
    val_loss, val_acc = learn.validate(cbs=None)
    print(f'[VAL] acc={val_acc:.4f}')
    try:
        interp = ClassificationInterpretation.from_learner(learn)
        print('[VAL] Confusion matrix (rows=true, cols=pred):')
        for row in interp.confusion_matrix(): print(row)
    except Exception:
        pass

if __name__ == '__main__':
    main()
