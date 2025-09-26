# scripts/autopilot.py
"""
Autopilot for TrackMania Nations Forever (supervised model).

Features:
- Confidence-aware smoothing (3-frame majority + confidence threshold)
- Off-track detection via HSV "road ratio" -> auto reset (press Enter)
- Press/release only when action changes

Usage (from project root):
  python scripts/autopilot.py --model models/best_cloning.pth \
    --monitor_top 100 --monitor_left 200 --monitor_w 1280 --monitor_h 720 \
    --hz 20 --conf_floor 0.35 --offtrack_ratio 0.12 --offtrack_frames 8

Requirements: mss, opencv-python, numpy, pillow, pynput, torch, torchvision
"""

import argparse
import time
from pathlib import Path

import numpy as np
import cv2
from mss import mss
from PIL import Image

import torch
import torch.nn as nn
import torchvision.transforms as T
import torchvision.models as models

from pynput.keyboard import Controller, Key

# --------------------------- CLI ---------------------------

def parse_args():
    p = argparse.ArgumentParser(description="TMNF Autopilot (supervised)")
    p.add_argument("--model", type=str, default=str(Path("models") / "best_cloning.pth"),
                   help="Path to saved checkpoint (.pth)")
    p.add_argument("--monitor_top", type=int, default=100)
    p.add_argument("--monitor_left", type=int, default=200)
    p.add_argument("--monitor_w", type=int, default=1280)
    p.add_argument("--monitor_h", type=int, default=720)
    p.add_argument("--hz", type=int, default=20, help="Control loop frequency")
    p.add_argument("--conf_floor", type=float, default=0.35,
                   help="Min softmax confidence to accept a new action")
    p.add_argument("--vote", type=int, default=3, help="Majority vote window size")
    p.add_argument("--offtrack_ratio", type=float, default=0.12,
                   help="Road ratio threshold; lower -> more likely off-track")
    p.add_argument("--offtrack_frames", type=int, default=8,
                   help="Consecutive frames below threshold to trigger reset")
    p.add_argument("--reset_hold", type=float, default=0.6, help="Seconds to hold Enter")
    p.add_argument("--reset_wait", type=float, default=1.0, help="Wait after reset")
    p.add_argument("--img_size", type=int, default=None,
                   help="Override img_size in checkpoint (optional)")
    p.add_argument("--debug", action="store_true", help="Print debug info")
    return p.parse_args()

# --------------------- Action mapping ----------------------

DEFAULT_ACTIONS = [
    "straight", "left", "right",
    "accelerate", "brake",
    "left+accelerate", "right+accelerate",
    "left+brake", "right+brake",
]

def action_to_keys_map():
    return {
        "straight": set(),
        "left": {Key.left},
        "right": {Key.right},
        "accelerate": {Key.up},
        "brake": {Key.down},
        "left+accelerate": {Key.left, Key.up},
        "right+accelerate": {Key.right, Key.up},
        "left+brake": {Key.left, Key.down},
        "right+brake": {Key.right, Key.down},
    }

# --------------------- Vision helpers ----------------------

def preprocess_tensor(frame_bgr, img_size):
    # crop bottom region slightly (helps focus on road), then resize/center crop
    h, w = frame_bgr.shape[:2]
    roi = frame_bgr[int(h * 0.40):, :]  # bottom 60%
    img = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(img)
    t = T.Compose([
        T.Resize((img_size + 16, img_size + 16)),
        T.CenterCrop(img_size),
        T.ToTensor(),
    ])
    return t(img).unsqueeze(0)

def estimate_road_ratio(frame_bgr):
    """
    Heuristic: road tends to be lower saturation + mid brightness.
    Returns ~[0..1], fraction of pixels in bottom ROI considered 'road'.
    TUNE thresholds for your theme/track if needed.
    """
    h, w = frame_bgr.shape[:2]
    roi = frame_bgr[int(h * 0.55):, :]  # bottom 45%
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lower = np.array([0, 0, 40], dtype=np.uint8)     # S low, V mid+
    upper = np.array([179, 80, 200], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)
    return float(mask.mean()) / 255.0  # 0..1

# ------------------- Keyboard helpers ---------------------

def change_keys_to(kb, active_keys, target_keys):
    # release keys not in target
    for k in list(active_keys):
        if k not in target_keys:
            try:
                kb.release(k)
            except Exception:
                pass
            active_keys.remove(k)
    # press new keys
    for k in target_keys:
        if k not in active_keys:
            try:
                kb.press(k)
            except Exception:
                pass
            active_keys.add(k)

def trigger_reset_enter(kb, active_keys, hold_sec=0.6, wait_after=1.0):
    # Release everything, press Enter to respawn/reset
    for k in list(active_keys):
        try:
            kb.release(k)
        except Exception:
            pass
        active_keys.remove(k)
    try:
        kb.press(Key.enter)
        time.sleep(hold_sec)
        kb.release(Key.enter)
    except Exception:
        pass
    time.sleep(wait_after)

# ---------------------- Load model ------------------------

def load_checkpoint(model_path, device, override_img_size=None):
    ckpt = torch.load(model_path, map_location=device)
    actions = ckpt.get("actions") or ckpt.get("label2idx") and \
              [k for k, _ in sorted(ckpt["label2idx"].items(), key=lambda kv: kv[1])] \
              or DEFAULT_ACTIONS
    img_size = override_img_size or ckpt.get("img_size", 112)

    model = models.resnet18(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, len(actions))
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, actions, img_size

def estimate_curve_bias(frame_bgr):
    """
    Returns (curve_score, bias) where:
      - curve_score ~ 0..1 (higher = sharper curve)
      - bias in {-1,0,1} meaning steer left / none / right suggestion
    Uses a simple road mask + scanlines to see where the road center is.
    """
    h, w = frame_bgr.shape[:2]
    roi = frame_bgr[int(h*0.55):, :]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # adaptive S/V band (more robust than hard-coded)
    s = hsv[:,:,1]; v = hsv[:,:,2]
    _, s_mask = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    _, v_mask = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    mask = cv2.bitwise_and(s_mask, v_mask)

    # sample a few rows from bottom up
    rows = [int(mask.shape[0]*r) for r in (0.85, 0.65, 0.5)]
    xs = []
    for r in rows:
        idxs = np.where(mask[r] > 0)[0]
        if len(idxs) > 0:
            xs.append(idxs.mean())
    if len(xs) < 2:
        return 0.0, 0  # not enough info

    # variance across rows ~ curvature proxy
    curve_score = float(np.clip(np.var(xs) / (w*w*0.02), 0.0, 1.0))
    center = w / 2.0
    bias = -1 if np.mean(xs) < center - w*0.03 else (1 if np.mean(xs) > center + w*0.03 else 0)
    return curve_score, bias


# ------------------------- Main --------------------------

def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # capture region
    MONITOR = {
        "top": args.monitor_top,
        "left": args.monitor_left,
        "width": args.monitor_w,
        "height": args.monitor_h,
    }
    period = 1.0 / max(1, args.hz)

    # model
    model, actions, img_size = load_checkpoint(args.model, device, args.img_size)
    action_to_keys = action_to_keys_map()
    idx2action = {i: a for i, a in enumerate(actions)}

    # io
    sct = mss()
    kb = Controller()
    active_keys = set()

    # smoothing & off-track
    history = []
    offtrack_frames = 0

    print("[INFO] Autopilot ready. Focus the game window.")
    print(f"[INFO] Actions: {actions}")
    print(f"[INFO] ROI: top={MONITOR['top']} left={MONITOR['left']} w={MONITOR['width']} h={MONITOR['height']}")

    last_action_idx = None
    while True:
        t0 = time.time()

        # grab frame
        img = np.array(sct.grab(MONITOR))[:, :, :3]  # BGRA->BGR later
        frame_bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

        # --- off-track detection ---
        road_ratio = estimate_road_ratio(frame_bgr)
        if road_ratio < args.offtrack_ratio:
            offtrack_frames += 1
        else:
            offtrack_frames = 0

        if offtrack_frames >= args.offtrack_frames:
            if args.debug:
                print(f"[AUTO] Off-track (ratio={road_ratio:.3f}) -> reset")
            trigger_reset_enter(kb, active_keys, hold_sec=args.reset_hold, wait_after=args.reset_wait)
            offtrack_frames = 0
            last_action_idx = None
            time.sleep(period)
            continue

        # preprocess & predict
        x = preprocess_tensor(frame_bgr, img_size).to(device)
        with torch.no_grad():
            logits = model(x)
            probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        pred_idx = int(probs.argmax())
        conf = float(probs[pred_idx])
        

        # smoothing: majority vote over last N frames
        history.append(pred_idx)
        if len(history) > args.vote:
            history.pop(0)
        vote_idx = max(set(history), key=history.count)

        # confidence floor: if too low, stick with last action (if exists)
        chosen_idx = vote_idx
        if conf < args.conf_floor and last_action_idx is not None:
            chosen_idx = last_action_idx

        # send keys only if action changed
        if chosen_idx != last_action_idx:
            act = idx2action[chosen_idx] if chosen_idx in idx2action else actions[chosen_idx]
            keys = action_to_keys.get(act, set())
            change_keys_to(kb, active_keys, keys)
            if args.debug:
                print(f"[ACT] {act} (conf={conf:.2f}, road={road_ratio:.2f})")
            last_action_idx = chosen_idx

        # timing
        dt = time.time() - t0
        if dt < period:
            time.sleep(period - dt)

if __name__ == "__main__":
    main()
