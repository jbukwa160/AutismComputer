# autopilot.py
import time
import numpy as np, cv2
from mss import mss
from PIL import Image
import torch, torch.nn as nn
import torchvision.transforms as T, torchvision.models as models
from pynput.keyboard import Controller, Key
import numpy as np, cv2
from pynput.keyboard import Controller, Key

MONITOR = {"top": 100, "left": 200, "width": 1280, "height": 720}  # <-- adjust
IMG_SIZE = 112
HZ = 20
PERIOD = 1.0 / HZ
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ACTIONS = [
    "straight","left","right","accelerate","brake",
    "left+accelerate","right+accelerate","left+brake","right+brake"
]
ACTION_TO_KEYS = {
    "straight": set(),
    "left": {Key.left}, "right": {Key.right},
    "accelerate": {Key.up}, "brake": {Key.down},
    "left+accelerate": {Key.left, Key.up},
    "right+accelerate": {Key.right, Key.up},
    "left+brake": {Key.left, Key.down},
    "right+brake": {Key.right, Key.down},
}

def load_model(path="models/best_cloning.pth"):
    ckpt = torch.load(path, map_location=DEVICE)
    model = models.resnet18(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, len(ACTIONS))
    model.load_state_dict(ckpt["model_state"])
    model.to(DEVICE).eval()
    return model

def preprocess(frame_bgr):
    img = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(img)
    t = T.Compose([T.Resize((128,128)), T.CenterCrop(IMG_SIZE), T.ToTensor()])
    return t(img).unsqueeze(0).to(DEVICE)

def change_keys(kb, active, target):
    # release old
    for k in list(active):
        if k not in target:
            try: kb.release(k)
            except: pass
            active.remove(k)
    # press new
    for k in target:
        if k not in active:
            try: kb.press(k)
            except: pass
            active.add(k)
def estimate_road_ratio(frame_bgr):
    """
    Heuristic: road tends to be darker/less saturated than grass/sky.
    TUNE the thresholds for your TMNF theme/track.
    Returns ratio [0..1] of pixels considered 'road' in a bottom ROI.
    """
    h, w = frame_bgr.shape[:2]
    roi = frame_bgr[int(h*0.55):h, :]  # bottom 45% of screen
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # Keep mid/low saturation + mid value (tune!)
    # Example: H any, S in [0, 80], V in [40, 200]
    lower = np.array([0, 0, 40], dtype=np.uint8)
    upper = np.array([179, 80, 200], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)
    ratio = float(mask.mean()) / 255.0  # 0..1 fraction
    return ratio

def trigger_reset_enter(kb, active_keys, hold_sec=0.6, wait_after=1.0):
    # Release everything, press Enter briefly to respawn/reset
    for k in list(active_keys):
        try: kb.release(k)
        except: pass
        active_keys.remove(k)
    try:
        kb.press(Key.enter)
        time.sleep(hold_sec)
        kb.release(Key.enter)
    except: 
        pass
    time.sleep(wait_after)  # let the game reset


if __name__ == "__main__":
    model = load_model()
    sct = mss()
    kb = Controller()
    active = set()
    hist = []
    print("Autopilot running. Focus the game window.")
    while True:
        img = np.array(sct.grab(MONITOR))[:, :, :3]
        frame = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
       
        road_ratio = estimate_road_ratio(frame)
        if road_ratio < OFFTRACK_THRESH:
            offtrack_frames += 1
        else:
            offtrack_frames = 0

        if offtrack_frames >= OFFTRACK_FRAMES:
            print("[AUTO] Off-track detected -> press Enter to reset")
            trigger_reset_enter(kb, active)
            offtrack_frames = 0
            # skip inference this iteration
            time.sleep(PERIOD)
            continue

        
        
        x = preprocess(frame)
        with torch.no_grad():
            logits = model(x)
            idx = logits.argmax(1).item()
        # small smoothing: 3-frame majority
        hist.append(idx)
        if len(hist) > 3: hist.pop(0)
        vote = max(set(hist), key=hist.count)

        keys = ACTION_TO_KEYS[ACTIONS[vote]]
        change_keys(kb, active, keys)
        time.sleep(PERIOD)
