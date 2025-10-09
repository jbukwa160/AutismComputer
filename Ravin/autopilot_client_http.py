# autopilot_client_http.py — HTTP client (pynput) with periodic UP tap
# - Ignores model's accelerate commands.
# - Presses Up Arrow (accelerate) once every N seconds (default: 1.0s), for a short hold.
# - Steer/Brake come from model as usual (LEFT/RIGHT/DOWN).
# - Optional Enter pulses.
#
# Run:
#   python autopilot_client_http.py --server http://127.0.0.1:8000 \
#     --monitor_top 100 --monitor_left 200 --monitor_w 1280 --monitor_h 720 \
#     --hz 8 --vote 3 --accel_period 1.0 --accel_hold 0.12 --debug

import argparse, time, io
import numpy as np
import cv2, requests
from mss import mss
from pynput.keyboard import Controller, Key

# --------------------------- CLI ---------------------------

def parse_args():
    p = argparse.ArgumentParser(description="TMNF HTTP client (pynput, periodic accelerate)")
    p.add_argument('--server', type=str, default='http://127.0.0.1:8000')
    # Screen capture ROI
    p.add_argument('--monitor_top', type=int, default=100)
    p.add_argument('--monitor_left', type=int, default=200)
    p.add_argument('--monitor_w', type=int, default=1280)
    p.add_argument('--monitor_h', type=int, default=720)
    # Loop pacing / voting
    p.add_argument('--hz', type=int, default=8, help='HTTP round-trip rate')
    p.add_argument('--vote', type=int, default=1, help='N-frame majority vote (1 = off)')
    # Upload preproc
    p.add_argument('--crop_bottom', type=float, default=0.40, help='fraction from top to crop (0..1)')
    p.add_argument('--jpeg_q', type=int, default=80, help='JPEG quality (lower=faster)')
    # Periodic accelerate pulse
    p.add_argument('--accel_period', type=float, default=1.0, help='Seconds between UP taps')
    p.add_argument('--accel_hold', type=float, default=0.12, help='How long to hold UP when tapped')
    # Optional Enter behavior
    p.add_argument('--press_enter', action='store_true', help='Press Enter once at startup')
    p.add_argument('--enter_every', type=float, default=0.0, help='If >0, press Enter every N seconds')
    p.add_argument('--debug', action='store_true')
    return p.parse_args()

# ----------------------- Helpers ---------------------------

def base_keys_for_action_no_up(action: str):
    """Map predicted action -> keys, EXCLUDING Up (accelerate)."""
    s = set()
    if action == 'left':                 s.add(Key.left)
    elif action == 'right':              s.add(Key.right)
    elif action == 'brake':              s.add(Key.down)
    elif action == 'left+brake':         s |= {Key.left, Key.down}
    elif action == 'right+brake':        s |= {Key.right, Key.down}
    # ignore 'accelerate', 'straight', and '+accelerate' variants on purpose
    return s

def apply_keys(kb: Controller, active: set, target: set):
    # Release what we don't need
    for k in list(active):
        if k not in target:
            try: kb.release(k)
            except: pass
            active.remove(k)
    # Press what we need
    for k in target:
        if k not in active:
            try: kb.press(k)
            except: pass
            active.add(k)

def crop_and_encode(frame_bgr, crop_bottom_frac=0.40, jpeg_q=80):
    h, w = frame_bgr.shape[:2]
    y0 = int(h * crop_bottom_frac)
    roi = frame_bgr[y0:, :]
    rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_LINEAR)
    ok, enc = cv2.imencode(".jpg", rgb, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_q)])
    if not ok: raise RuntimeError("JPEG encode failed")
    return enc.tobytes()

def pulse_enter(kb: Controller, hold=0.30):
    kb.press(Key.enter); time.sleep(hold); kb.release(Key.enter)

def pulse_up(kb: Controller, hold=0.12):
    kb.press(Key.up); time.sleep(hold); kb.release(Key.up)

# -------------------------- Main ---------------------------

def main():
    args = parse_args()

    sct = mss()
    MONITOR = {"top": args.monitor_top, "left": args.monitor_left, "width": args.monitor_w, "height": args.monitor_h}
    period = 1.0 / max(1, args.hz)

    # Discover class order from server
    server = args.server.rstrip('/')
    try:
        r = requests.get(f"{server}/health", timeout=5)
        r.raise_for_status()
        actions = r.json().get("actions") or []
        if not actions:
            actions = ['straight','left','right','accelerate','brake',
                       'left+accelerate','right+accelerate','left+brake','right+brake']
    except Exception:
        actions = ['straight','left','right','accelerate','brake',
                   'left+accelerate','right+accelerate','left+brake','right+brake']

    kb = Controller()
    active = set()
    history = []

    # optional Enter at start
    if args.press_enter:
        pulse_enter(kb)

    # small kick to get moving
    pulse_up(kb, hold=max(0.08, min(args.accel_hold, 0.3)))
    last_up = time.time()

    print("[INFO] Client ready. Focus the game window (windowed/borderless). PowerShell as Admin helps if inputs are ignored.")

    last_enter = time.time()
    while True:
        t0 = time.time()

        # --- periodic UP tap (independent of predictions) ---
        now = time.time()
        if now - last_up >= args.accel_period:
            pulse_up(kb, hold=args.accel_hold)
            last_up = now
            if args.debug:
                print("[UP] tap")

        # --- capture & send to server ---
        frame = np.array(sct.grab(MONITOR))[:, :, :3]
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        payload = crop_and_encode(frame, args.crop_bottom, args.jpeg_q)

        files = {"frame": ("frame.jpg", io.BytesIO(payload), "image/jpeg")}
        try:
            r = requests.post(f"{server}/predict", files=files, timeout=5)
            r.raise_for_status()
            out = r.json()
            action = out.get("action", "straight")
            conf = float(out.get("confidence", 0.0))
        except Exception as e:
            # Network/model hiccup -> keep steering/brake as-is; still tapping UP
            if args.debug: print("[ERR request]", e)
            action, conf = "straight", 0.0

        # --- majority vote (optional) ---
        try:
            idx = actions.index(action)
        except ValueError:
            idx = actions.index("straight") if "straight" in actions else 0
        history.append(idx)
        if len(history) > args.vote:
            history.pop(0)
        vote_idx = max(set(history), key=history.count)
        vote_action = actions[vote_idx]

        # --- build target WITHOUT Up (we tap Up separately) ---
        target = base_keys_for_action_no_up(vote_action)
        apply_keys(kb, active, target)

        # optional periodic Enter
        if args.enter_every > 0 and (now - last_enter) >= args.enter_every:
            pulse_enter(kb); last_enter = now

        if args.debug:
            def k2s(s):
                names = []
                for k in s:
                    if   k == Key.down: names.append("DOWN")
                    elif k == Key.left: names.append("LEFT")
                    elif k == Key.right: names.append("RIGHT")
                    elif k == Key.enter: names.append("ENTER")
                    else: names.append(str(k))
                return "{" + ",".join(names) + "}"
            print(f"[ACT] vote={vote_action:<18s} conf={conf:.2f} steer/brake={k2s(target)}")

        # pace loop
        dt = time.time() - t0
        if dt < period:
            time.sleep(period - dt)

if __name__ == "__main__":
    main()
