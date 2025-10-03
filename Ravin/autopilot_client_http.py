# autopilot_client_http.py
# Client that: grabs screen -> POST to FastAPI server -> receives action -> presses keys.
# Slow is fine; this is an explicit request/response loop.

import argparse, time, io
from pathlib import Path
import numpy as np, cv2, requests
from mss import mss
from PIL import Image
from pynput.keyboard import Controller, Key

def parse_args():
    p = argparse.ArgumentParser(description="HTTP client autopilot for TMNF")
    p.add_argument('--server', type=str, default='http://127.0.0.1:8000', help='FastAPI server base URL')
    p.add_argument('--monitor_top', type=int, default=100)
    p.add_argument('--monitor_left', type=int, default=200)
    p.add_argument('--monitor_w', type=int, default=1280)
    p.add_argument('--monitor_h', type=int, default=720)
    p.add_argument('--hz', type=int, default=10, help='Target round-trip rate (lower is fine)')
    p.add_argument('--vote', type=int, default=1, help='N-frame majority vote (1=off)')
    p.add_argument('--crop_bottom', type=float, default=0.40, help='fraction from top to crop (0..1)')
    p.add_argument('--jpeg_q', type=int, default=80, help='JPEG quality for upload')
    p.add_argument('--debug', action='store_true')
    return p.parse_args()

def action_to_keys_map(actions):
    # Build mapping at runtime (server sends action strings)
    m = {a:set() for a in actions}
    if 'left' in m: m['left'] = {Key.left}
    if 'right' in m: m['right'] = {Key.right}
    if 'accelerate' in m: m['accelerate'] = {Key.up}
    if 'brake' in m: m['brake'] = {Key.down}
    if 'left+accelerate' in m: m['left+accelerate'] = {Key.left, Key.up}
    if 'right+accelerate' in m: m['right+accelerate'] = {Key.right, Key.up}
    if 'left+brake' in m: m['left+brake'] = {Key.left, Key.down}
    if 'right+brake' in m: m['right+brake'] = {Key.right, Key.down}
    # straight = empty set
    return m

def apply_keys(kb, active_keys, target_keys):
    # release keys not needed
    for k in list(active_keys):
        if k not in target_keys:
            try: kb.release(k)
            except: pass
            active_keys.remove(k)
    # press required
    for k in target_keys:
        if k not in active_keys:
            try: kb.press(k)
            except: pass
            active_keys.add(k)

def crop_and_encode(frame_bgr, crop_bottom_frac=0.40, jpeg_q=80):
    h, w = frame_bgr.shape[:2]
    y0 = int(h * crop_bottom_frac)
    roi = frame_bgr[y0:, :]
    rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    # Optional: downscale to reduce upload size (keeps latency low)
    target = 256
    rgb = cv2.resize(rgb, (target, target), interpolation=cv2.INTER_LINEAR)
    ok, enc = cv2.imencode(".jpg", rgb, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_q)])
    if not ok: raise RuntimeError("JPEG encode failed")
    return enc.tobytes()

def main():
    args = parse_args()
    server = args.server.rstrip("/")
    sct = mss()
    MONITOR = {"top": args.monitor_top, "left": args.monitor_left, "width": args.monitor_w, "height": args.monitor_h}
    period = 1.0 / max(1, args.hz)

    # Discover server actions (vocab) via /health
    try:
        r = requests.get(f"{server}/health", timeout=5)
        r.raise_for_status()
        actions = r.json().get("actions") or []
        if not actions:
            # Fallback common order if server doesn't report
            actions = ['straight','left','right','accelerate','brake',
                       'left+accelerate','right+accelerate','left+brake','right+brake']
        if args.debug: print("[INFO] Server actions:", actions)
    except Exception as e:
        print("[WARN] Could not fetch /health:", e)
        actions = ['straight','left','right','accelerate','brake',
                   'left+accelerate','right+accelerate','left+brake','right+brake']

    a2k = action_to_keys_map(actions)
    kb = Controller(); active = set()
    history = []

    # small kickstart
    kb.press(Key.up); time.sleep(0.4); kb.release(Key.up)
    print("[INFO] Client ready. Focus the game window.")

    while True:
        t0 = time.time()
        # Grab screen
        frame = np.array(sct.grab(MONITOR))[:, :, :3]
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

        # Encode JPEG
        payload = crop_and_encode(frame, args.crop_bottom, args.jpeg_q)

        # Send to server -> predict
        files = {"frame": ("frame.jpg", io.BytesIO(payload), "image/jpeg")}
        try:
            r = requests.post(f"{server}/predict", files=files, timeout=5)
            r.raise_for_status()
            out = r.json()
            action = out.get("action", "straight")
            conf = float(out.get("confidence", 0.0))
        except Exception as e:
            if args.debug: print("[ERR] request failed:", e)
            action, conf = "straight", 0.0

        # Voting on client (optional)
        try:
            idx = actions.index(action)
        except ValueError:
            idx = actions.index("straight") if "straight" in actions else 0
        history.append(idx)
        if len(history) > args.vote:
            history.pop(0)
        vote_idx = max(set(history), key=history.count)
        vote_action = actions[vote_idx]

        # Press keys for the voted action
        keys = a2k.get(vote_action, set())
        apply_keys(kb, active, keys)

        if args.debug:
            print(f"[ACT] {vote_action:<18s} | conf={conf:.2f}")

        # Pace loop
        dt = time.time() - t0
        if dt < period:
            time.sleep(period - dt)

if __name__ == "__main__":
    main()
