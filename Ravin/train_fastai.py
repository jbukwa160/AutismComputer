# train_fastai.py
from pathlib import Path
import re, argparse, numpy as np
from fastai.vision.all import *
from torch.utils.data import WeightedRandomSampler

ACTIONS = ['straight','left','right','accelerate','brake',
           'left+accelerate','right+accelerate','left+brake','right+brake']
ACTION_SET = set(ACTIONS)
PAT = re.compile(r'__label-([a-z+\-]+)__')

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_root', type=str, default='data')
    p.add_argument('--models_dir', type=str, default='models')
    p.add_argument('--arch', type=str, default='resnet34', choices=['resnet18','resnet34','resnet50'])
    p.add_argument('--img', type=int, default=128)
    p.add_argument('--bs', type=int, default=64)
    p.add_argument('--epochs', type=int, default=15)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--sampler', action='store_true')
    return p.parse_args()

def label_from_name(p:Path):
    m = PAT.search(p.name)
    if not m: raise ValueError(f"Cannot parse label from: {p.name}")
    lbl = m.group(1)
    return lbl if lbl in ACTION_SET else 'straight'

def make_dls(root:Path, img_sz:int, bs:int, sampler:bool):
    files = get_image_files(root)
    assert len(files) > 0, f'No images found under {root} (expected session_*/images/*.jpg)'

    dblock = DataBlock(
        blocks=(ImageBlock, CategoryBlock()),   # let fastai build vocab from data
        get_items=get_image_files,
        get_y=label_from_name,
        splitter=RandomSplitter(valid_pct=0.1, seed=42),
        item_tfms=Resize(img_sz, method=ResizeMethod.Pad, pad_mode=PadMode.Reflection),
        batch_tfms=[*aug_transforms(do_flip=False, max_rotate=3, max_zoom=1.05, max_warp=0.05, max_lighting=0.2),
                    Normalize.from_stats(*imagenet_stats)]
    )
    dls = dblock.dataloaders(root, bs=bs, num_workers=0)

    if sampler:
        train_items = list(map(Path, dls.train.items))
        ys = np.array([dls.vocab.o2i[label_from_name(p)] for p in train_items], dtype=np.int64)
        cls_counts = np.bincount(ys, minlength=len(dls.vocab))
        inv = 1.0 / np.maximum(1, cls_counts)
        sample_w = inv[ys]
        w_sampler = WeightedRandomSampler(weights=sample_w, num_samples=len(sample_w), replacement=True)
        dls.train = dls.train.new(shuffle=False, sampler=w_sampler, drop_last=dls.train.drop_last, bs=bs, num_workers=0)

    print('[INFO] fastai vocab (order used by the model):', list(dls.vocab))
    return dls

def get_arch(name:str):
    return dict(resnet18=resnet18, resnet34=resnet34, resnet50=resnet50)[name]

def main():
    args = parse_args()
    data_root = Path(args.data_root)
    if not any((data_root.glob('session_*/images'))):
        raise SystemExit(f'No session folders under {data_root}. Expected data/session_*/images/*.jpg')

    dls = make_dls(data_root, args.img, args.bs, args.sampler)
    arch = get_arch(args.arch)
    learn = cnn_learner(dls, arch, metrics=accuracy, loss_func=CrossEntropyLossFlat())
    learn.fine_tune(args.epochs, base_lr=args.lr)

    models_dir = Path(args.models_dir); models_dir.mkdir(parents=True, exist_ok=True)
    export_path = models_dir / 'fastai_cloning.pkl'
    learn.export(export_path)
    print(f'[SAVE] Exported fastai learner to {export_path}')

    val_loss, val_acc = learn.validate()
    print(f'[VAL] acc={val_acc:.4f}')
    interp = ClassificationInterpretation.from_learner(learn)
    print('[VAL] Confusion matrix (rows=true, cols=pred):')
    for row in interp.confusion_matrix(): print(row)

if __name__ == '__main__':
    main()
