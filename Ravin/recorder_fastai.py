# recorder_fastai.py
# Direct-to-disk recorder for TrackMania Nations Forever.
# Filenames encode the label, so no CSV is needed.
#
# Controls while this script runs (focus the game window):
#   r : start a new recording session folder
#   t : toggle recording on/off
#   q or ESC : quit
# Drive with ARROW KEYS (Up/Down/Left/Right).
#
# Output: data/<session>/images/<ts>__label-<ACTION>__keys-<KSTR>.jpg
# Example: 1737912345__label-left+accelerate__keys-U,L.jpg

import time, os, cv2, numpy as np
from pathlib import Path
from mss import mss
from pynput import keyboard

# ====== CONFIG: adjust these ======
DATA_ROOT = Path("data")
MONITOR   = {"top": 100, "left": 200, "width": 1280, "height": 720}  # ROI of TMNF window
FPS       = 12
# ==================================

ACTIONS = [
    "straight","left","right","accelerate","brake",
    "left+accelerate","right+accelerate","left+brake","right+brake"
]

key_state = set()
recording = False
session_dir = None
sct = mss()

def keyset_to_action(ks):
    from pynput.keyboard import Key
    if Key.left in ks and Key.up   in ks: return "left+accelerate"
    if Key.right in ks and Key.up  in ks: return "right+accelerate"
    if Key.left in ks and Key.down in ks: return "left+brake"
    if Key.right in ks and Key.down in ks: return "right+brake"
    if Key.left in ks:  return "left"
    if Key.right in ks: return "right"
    if Key.up in ks:    return "accelerate"
    if Key.down in ks:  return "brake"
    return "straight"

def encode_keys(ks):
    # For filename: U=Up, D=Down, L=Left, R=Right (sorted, comma-separated)
    from pynput.keyboard import Key
    letters = []
    if Key.up in ks:    letters.append('U')
    if Key.down in ks:  letters.append('D')
    if Key.left in ks:  letters.append('L')
    if Key.right in ks: letters.append('R')
    return ",".join(letters) if letters else "NONE"

def start_session():
    global session_dir
    sess = f"session_{int(time.time())}"
    session_dir = DATA_ROOT / sess / "images"
    session_dir.mkdir(parents=True, exist_ok=True)
    print(f"[REC] Started session: {session_dir.parent}")
    return session_dir

def on_press(key):
    global recording, session_dir
    if key == keyboard.Key.esc:
        recording = False
        return False
    # hotkeys
    try:
        if key.char == 'r' and not recording:
            start_session()
            recording = True
            print("[REC] recording ON")
            return
        if key.char == 't':
            recording = not recording
            print(f"[REC] recording {'ON' if recording else 'OFF'}")
            return
        if key.char == 'q':
            recording = False
            return False
    except Exception:
        pass
    # arrow/WASD → state
    from pynput.keyboard import Key
    if key in (Key.up,Key.down,Key.left,Key.right):
        key_state.add(key)
    try:
        if key.char == 'w': key_state.add(Key.up)
        if key.char == 's': key_state.add(Key.down)
        if key.char == 'a': key_state.add(Key.left)
        if key.char == 'd': key_state.add(Key.right)
    except Exception:
        pass

def on_release(key):
    from pynput.keyboard import Keyr
    if key in key_state: key_state.remove(key)
    try:
        if key.char == 'w' and Key.up in key_state: key_state.remove(Key.up)
        if key.char == 's' and Key.down in key_state: key_state.remove(Key.down)
        if key.char == 'a' and Key.left in key_state: key_state.remove(Key.left)
        if key.char == 'd' and Key.right in key_state: key_state.remove(Key.right)
    except Exception:
        pass

def main():
    global recording, session_dir
    DATA_ROOT.mkdir(exist_ok=True)
    sleep(5)
    print("Controls: r=start, t=pause/resume, q/ESC=quit. Drive with ARROW KEYS.")
    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()

    interval = 1.0 / FPS
    last = 0.0
    try:
        while True:
            now = time.time()
            if now - last < interval:
                time.sleep(0.003)
                continue
            last = now
            if not recording or session_dir is None:
                continue
            frame = np.array(sct.grab(MONITOR))[:, :, :3]
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

            action = keyset_to_action(key_state)
            kstr   = encode_keys(key_state)
            ts     = int(now * 1000)
            fname  = f"{ts}__label-{action}__keys-{kstr}.jpg"
            cv2.imwrite(str(session_dir / fname), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    except KeyboardInterrupt:
        pass
    listener.stop()
    print("Recorder stopped.")

if __name__ == "__main__":
    
    main()
