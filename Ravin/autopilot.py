# scripts/autopilot.py
"""
Autopilot for TrackMania Nations Forever (supervised model).

Keeps your original working flow, plus throttle controls:
- --force_accel (default ON): add Up Arrow to any action that doesn't include 'brake'
- --map_straight_to_accel (default ON): treat 'straight' as 'accelerate'
- --hold_accel (default OFF): sticky throttle; press Up once and never release
- --brake_wins (default ON): if action has 'brake', remove Up even if forcing

Usage:
  python scripts/autopilot.py --model models/best_cloning.pth \
    --monitor_top 100 --monitor_left 200 --monitor_w 1280 --monitor_h 720 \
    --hz 20 --conf_floor 0.35 --offtrack_ratio 0.12 --offtrack_frames 8 \
    --force_accel 1 --map_straight_to_accel 1 --brake_wins 1 --hold_accel 0

Requirements: mss, opencv-python, numpy, pillow, pynput, torch, torchvision
"""

import argparse, time
from pathlib import Path
import numpy as np, cv2
from mss import mss
from PIL import Image

import torch
import torch.nn as nn
import torchvision.transforms as T
import torchvision.models as models

from pynput.keyboard import Controller, Key

# --------------------------- CLI ---------------------------

def parse_args():
    p = argparse.ArgumentParser(description="TMNF Autopilot (supervised, local model)")
    p.add_argument("--model", type=str, default=str(Path("models") / "best_cloning.pth"),
                   help="Path to saved checkpoint (.pth)")
    p.add_argument("--monitor_top", type=int, default=100)
    p.add_argument("--monitor_left", type=int, default=200)
    p.add_argument("--monitor_w", type=int, default=1280)
    p.add_argument("--monitor_h", type=int, default=720)
    p.add_argument("--hz", type=int, default=20, help="Control loop frequency (Hz)")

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

    # NEW throttle controls
    p.add_argument("--force_accel", type=int, default=1,
                   help="1=add Up Arrow to actions that don't include 'brake' (default 1)")
    p.add_argument("--map_straight_to_accel", type=int, default=1,
                   help="1=map 'straight' to 'accelerate' (default 1)")
    p.add_argument("--hold_accel", type=int, default=0,
                   help="1=press Up once at start, never release (sticky throttle)")
    p.add_argument("--brake_wins", type=int, default=1,
                   help="1=remove Up if action contains 'brake' even when forcing")
    return p.parse_args()

# --------------------- Action mapping ----------------------

DEFAULT_ACTIONS = [
    "straight","left","right","accelerate","brake",
    "left+accelerate","right+accelerate","left+brake","right+brake",
]

def base_action_to_keys():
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

def build_target_keys(act: str, base_map: dict, force_accel: bool, map_straight: bool, brake_wins: bool):
    keys = set(base_map.get(act, set()))
    # Optionally map 'straight' to accelerate
    if map_straight and act == "straight":
        keys.add(Key.up)
    # Force accelerate if not braking
    braking = ("brake" in act)
    if force_accel and not braking:
        keys.add(Key.up)
    # Ensure brake overrides accelerate if requested
    if brake_wins and braking and Key.up in keys:
        keys.discard(Key.up)
    return keys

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
    """Heuristic road ratio in bottom ROI. Tune if needed."""
    h, w = frame_bgr.shape[:2]
    roi = frame_bgr[int(h * 0.55):, :]  # bottom 45%
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lower = np.array([0, 0, 40], dtype=np.uint8)
    upper = np.array([179, 80, 200], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)
    return float(mask.mean()) / 255.0

# ------------------- Keyboard helpers ---------------------

def change_keys_to(kb, active_keys, target_keys, sticky_up=False):
    """Press/release diff; if sticky_up, never release/press Key.up here."""
    eff_target = set(target_keys)
    if sticky_up and Key.up in eff_target:
        eff_target.remove(Key.up)

    # release
    for k in list(active_keys):
        if k not in eff_target:
            try: kb.release(k)
            except Exception: pass
            active_keys.remove(k)
    # press
    for k in eff_target:
        if k not in active_keys:
            try: kb.press(k)
            except Exception: pass
            active_keys.add(k)

def trigger_reset_enter(kb, active_keys, hold_sec=0.6, wait_after=1.0):
    # Release everything (but if sticky_up true, caller will re-press Up after)
    for k in list(active_keys):
        try: kb.release(k)
        except Exception: pass
        active_keys.remove(k)
    try:
        kb.press(Key.enter); time.sleep(hold_sec); kb.release(Key.enter)
    except Exception: pass
    time.sleep(wait_after)

# ---------------------- Load model ------------------------

def load_checkpoint(model_path, device, override_img_size=None):
    ckpt = torch.load(model_path, map_location=device)
    if "actions" in ckpt and ckpt["actions"]:
        actions = list(ckpt["actions"])
    elif "label2idx" in ckpt and ckpt["label2idx"]:
        actions = [k for k,_ in sorted(ckpt["label2idx"].items(), key=lambda kv: kv[1])]
    else:
        actions = DEFAULT_ACTIONS
    img_size = override_img_size or ckpt.get("img_size", 112)

    model = models.resnet18(weights=None)  # modern API
    model.fc = nn.Linear(model.fc.in_features, len(actions))
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, actions, img_size

# ------------------------- Main --------------------------

def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    MONITOR = {
        "top": args.monitor_top,
        "left": args.monitor_left,
        "width": args.monitor_w,
        "height": args.monitor_h,
    }
    period = 1.0 / max(1, args.hz)

    model, actions, img_size = load_checkpoint(args.model, device, args.img_size)
    base_map = base_action_to_keys()
    idx2action = {i: a for i, a in enumerate(actions)}

    sct = mss()
    kb = Controller()
    active_keys = set()

    history = []
    offtrack_frames = 0
    last_action_idx = None

    # STICKY throttle option
    sticky_up = bool(args.hold_accel)
    if sticky_up:
        try:
            kb.press(Key.up)
            print("[INFO] Sticky throttle enabled: holding Up Arrow continuously.")
        except Exception:
            pass

    print("[INFO] Autopilot ready. Focus the game window.")
    if args.debug:
        print(f"[INFO] Actions (model vocab): {actions}")
        print(f"[INFO] ROI: {MONITOR}")
        print(f"[INFO] img_size={img_size} force_accel={args.force_accel} map_straight={args.map_straight_to_accel} "
              f"brake_wins={args.brake_wins} hold_accel={args.hold_accel}")

    while True:
        t0 = time.time()

        # grab frame
        img = np.array(sct.grab(MONITOR))[:, :, :3]
        frame_bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

        # off-track detection
        road_ratio = estimate_road_ratio(frame_bgr)
        if road_ratio < args.offtrack_ratio:
            offtrack_frames += 1
        else:
            offtrack_frames = 0

        if offtrack_frames >= args.offtrack_frames:
            if args.debug:
                print(f"[AUTO] Off-track (ratio={road_ratio:.3f}) -> reset")
            trigger_reset_enter(kb, active_keys, hold_sec=args.reset_hold, wait_after=args.reset_wait)
            # re-assert sticky throttle if enabled
            if sticky_up:
                try: kb.press(Key.up)
                except Exception: pass
            offtrack_frames = 0
            last_action_idx = None
            time.sleep(period)
            continue

        # predict
        x = preprocess_tensor(frame_bgr, img_size).to(device)
        with torch.no_grad():
            logits = model(x)
            probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        pred_idx = int(probs.argmax())
        conf = float(probs[pred_idx])

        # smoothing
        history.append(pred_idx)
        if len(history) > args.vote:
            history.pop(0)
        vote_idx = max(set(history), key=history.count)

        # confidence floor
        chosen_idx = vote_idx
        if conf < args.conf_floor and last_action_idx is not None:
            chosen_idx = last_action_idx

        if chosen_idx != last_action_idx:
            act = idx2action.get(chosen_idx, actions[chosen_idx])
            # Build key set with throttle policy
            keys = build_target_keys(
                act,
                base_map,
                force_accel=bool(args.force_accel),
                map_straight=bool(args.map_straight_to_accel),
                brake_wins=bool(args.brake_wins),
            )
            change_keys_to(kb, active_keys, keys, sticky_up=sticky_up)
            if args.debug:
                accel_flag = "(+UP)" if (Key.up in keys or sticky_up) else ""
                print(f"[ACT] {act} {accel_flag} | conf={conf:.2f} | road={road_ratio:.2f}")
            last_action_idx = chosen_idx

        dt = time.time() - t0
        if dt < period:
            time.sleep(period - dt)

if __name__ == "__main__":
    main()
