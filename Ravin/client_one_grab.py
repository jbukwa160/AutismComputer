# client_one_grab.py
import requests, time, io
from mss import mss
import numpy as np
import cv2
from PIL import Image

SERVER = "http://127.0.0.1:5055"
MONITOR = {"top": 100, "left": 200, "width": 800, "height": 450}  # <-- adjust to your TMNF window

# 1) Start session
session = f"grab_{int(time.time())}"
requests.post(f"{SERVER}/start_session", json={"session": session}).raise_for_status()
print("Session:", session)

# 2) Grab one frame
sct = mss()
img = np.array(sct.grab(MONITOR))[:, :, :3]        # BGRA -> BGR
frame_bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)  # ensure BGR

# 3) JPEG encode and send with a label (e.g., 'straight')
_, enc = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
buf = io.BytesIO(enc.tobytes()); buf.seek(0)
files = {"frame": ("frame.jpg", buf, "image/jpeg")}
data = {"session": session, "action": "straight", "timestamp": str(time.time()), "meta": ""}
r = requests.post(f"{SERVER}/label", files=files, data=data)
r.raise_for_status()
print("Sent one real grab:", r.json())
