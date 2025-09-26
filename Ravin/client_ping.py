# client_ping.py
import requests, io, time
from PIL import Image

SERVER = "http://127.0.0.1:5055"
session_name = None

# 1) Start session
r = requests.post(f"{SERVER}/start_session", json={"session": "test_session"})
r.raise_for_status()
session_name = r.json()["session"]
print("Session:", session_name)

# 2) Create a tiny test image in memory and send it as 'accelerate'
img = Image.new("RGB", (64, 64), (255, 0, 0))
buf = io.BytesIO(); img.save(buf, format="JPEG"); buf.seek(0)

files = {"frame": ("frame.jpg", buf, "image/jpeg")}
data = {"session": session_name, "action": "accelerate", "timestamp": str(time.time()), "meta": ""}
r = requests.post(f"{SERVER}/label", files=files, data=data)
r.raise_for_status()
print("Sent one test frame:", r.json())
