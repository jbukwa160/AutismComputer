# recorder.py
import requests, time, io, os
import numpy as np, cv2
from mss import mss
from pynput import keyboard
from PIL import Image

SERVER = "http://127.0.0.1:5055"
MONITOR = {"top": 100, "left": 200, "width": 1280, "height": 720}  # <-- adjust
CAPTURE_FPS = 12

key_state = set()
recording = False
session = None
sct = mss()

def keyset_to_action(ks):
    if keyboard.Key.left in ks and keyboard.Key.up in ks: return "left+accelerate"
    if keyboard.Key.right in ks and keyboard.Key.up in ks: return "right+accelerate"
    if keyboard.Key.left in ks and keyboard.Key.down in ks: return "left+brake"
    if keyboard.Key.right in ks and keyboard.Key.down in ks: return "right+brake"
    if keyboard.Key.left in ks: return "left"
    if keyboard.Key.right in ks: return "right"
    if keyboard.Key.up in ks: return "accelerate"
    if keyboard.Key.down in ks: return "brake"
    return "straight"

def send_frame(action):
    global session
    img = np.array(sct.grab(MONITOR))[:, :, :3]
    frame_bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    _, enc = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    buf = io.BytesIO(enc.tobytes()); buf.seek(0)
    files = {"frame": ("frame.jpg", buf, "image/jpeg")}
    data = {"session": session, "action": action, "timestamp": str(time.time()), "meta": ""}
    r = requests.post(f"{SERVER}/label", files=files, data=data, timeout=5)
    r.raise_for_status()

def on_press(key):
    global session, recording
    if key == keyboard.Key.esc:
        recording = False
        return False
    if hasattr(key, "char") and key.char in ("r", "t", "q"):
        if key.char == "r" and not recording:
            # start session
            session = f"session_{int(time.time())}"
            requests.post(f"{SERVER}/start_session", json={"session": session}).raise_for_status()
            print("[REC] Started:", session)
            recording = True
        elif key.char == "t":
            recording = not recording
            print(f"[REC] {'Resumed' if recording else 'Paused'}")
        elif key.char == "q":
            recording = False
            return False
        return
    # arrow keys and WASD (optional)
    if key in (keyboard.Key.up, keyboard.Key.down, keyboard.Key.left, keyboard.Key.right):
        key_state.add(key)
    if hasattr(key, "char"):
        if key.char == "w": key_state.add(keyboard.Key.up)
        if key.char == "s": key_state.add(keyboard.Key.down)
        if key.char == "a": key_state.add(keyboard.Key.left)
        if key.char == "d": key_state.add(keyboard.Key.right)

def on_release(key):
    if key in key_state:
        key_state.remove(key)
    if hasattr(key, "char"):
        if key.char == "w" and keyboard.Key.up in key_state: key_state.remove(keyboard.Key.up)
        if key.char == "s" and keyboard.Key.down in key_state: key_state.remove(keyboard.Key.down)
        if key.char == "a" and keyboard.Key.left in key_state: key_state.remove(keyboard.Key.left)
        if key.char == "d" and keyboard.Key.right in key_state: key_state.remove(keyboard.Key.right)

if __name__ == "__main__":
    print("Controls: r=start, t=pause/resume, q/ESC=quit. Drive with ARROW KEYS.")
    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()
    last_action = None
    interval = 1.0 / CAPTURE_FPS
    try:
        while True:
            if not recording or session is None:
                time.sleep(0.05); continue
            action = keyset_to_action(key_state)
            # send on change or at least every 0.5s
            now = time.time()
            if action != last_action or int(now*2) % 1 == 0:
                try:
                    send_frame(action)
                    last_action = action
                except Exception as e:
                    print("[ERR]", e)
            time.sleep(interval)
    except KeyboardInterrupt:
        pass
    listener.stop()
    print("Recorder stopped.")
