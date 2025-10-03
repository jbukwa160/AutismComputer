# autopilot_fastai.py
# Baseline autopilot using a fastai exported learner (.pkl).
# Softmax single-label: fastai's predict returns (label, index, probs).

import argparse, time
from pathlib import Path
import numpy as np, cv2
from mss import mss
from PIL import Image

from fastai.vision.all import *
from pynput.keyboard import Controller, Key

ACTIONS = ['straight','left','right','accelerate','brake',
           'left+accelerate','right+accelerate','left+brake','right+brake']

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model', type=str, default=str(Path('models')/'fastai_cloning.pkl'))
    p.add_argument('--monitor_top', type=int, default=100)
    p.add_argument('--monitor_left', type=int, default=200)
    p.add_argument('--monitor_w', type=int, default=1280)
    p.add_argument('--monitor_h', type=int, default=720)
    p.add_argument('--hz', type=int, default=20)
    p.add_argument('--vote', type=int, default=1, help='N-frame majority voting (1 = off)')
    p.add_argument('--crop_bottom', type=float, default=0.40, help='fraction from top to crop (0..1)')
    p.add_argument('--debug', action='store_true')
    return p.parse_args()

def action_to_keys_map():
    return {
        'straight': set(),
        'left': {Key.left},
        'right': {Key.right},
        'accelerate': {Key.up},
        'brake': {Key.down},
        'left+accelerate': {Key.left, Key.up},
        'right+accelerate': {Key.right, Key.up},
        'left+brake': {Key.left, Key.down},
        'right+brake': {Key.right, Key.down},
    }

def apply_keys(kb, active_keys, target_keys):
    for k in list(active_keys):
        if k not in target_keys:
            try: kb.release(k)
            except: pass
            active_keys.remove(k)
    for k in target_keys:
        if k not in active_keys:
            try: kb.press(k)
            except: pass
            active_keys.add(k)

def preprocess_for_learner(frame_bgr, crop_bottom_frac=0.40, size=224):
    h, w = frame_bgr.shape[:2]
    y0 = int(h * crop_bottom_frac)
    roi = frame_bgr[y0:, :]
    rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb).resize((size, size), Image.BILINEAR)
    return PILImage.create(img)

def main():
    args = parse_args()
    learn = load_learner(args.model)  # restores transforms too
    vocab = list(learn.dls.vocab)
    assert vocab == ACTIONS, f"Model vocab {vocab} != expected ACTIONS {ACTIONS}"

    sct = mss()
    MONITOR = {"top": args.monitor_top, "left": args.monitor_left,
               "width": args.monitor_w, "height": args.monitor_h}
    period = 1.0 / max(1, args.hz)

    kb = Controller()
    active = set()
    a2k = action_to_keys_map()
    history = []

    if args.debug:
        print('[INFO] Loaded fastai learner:', args.model)
        print('[INFO] Vocab:', vocab)
        print('[INFO] ROI:', MONITOR)

    # Kickstart
    kb.press(Key.up); time.sleep(0.5); kb.release(Key.up)

    while True:
        t0 = time.time()
        frame = np.array(sct.grab(MONITOR))[:, :, :3]
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

        x = preprocess_for_learner(frame, args.crop_bottom, size=224)
        # predict returns (label, tensor idx, probs tensor)
        lbl, idx, probs = learn.predict(x)
        idx = int(idx)
        probs = probs.numpy()
        pred = idx

        history.append(pred)
        if len(history) > args.vote:
            history.pop(0)
        vote = max(set(history), key=history.count)

        act = ACTIONS[vote]
        keys = a2k.get(act, set())
        apply_keys(kb, active, keys)

        if args.debug:
            print(f"[ACT] {act:<18s} | conf={float(probs[vote]):.2f}")

        dt = time.time() - t0
        if dt < period:
            time.sleep(period - dt)

if __name__ == '__main__':
    main()
