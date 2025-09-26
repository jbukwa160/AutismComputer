# server.py
from flask import Flask, request, jsonify
import os, io, time, csv
from PIL import Image

app = Flask(__name__)
DATA_DIR = "data"

def ensure_session_dir(sess):
    d = os.path.join(DATA_DIR, sess)
    imgd = os.path.join(d, "images")
    os.makedirs(imgd, exist_ok=True)
    return d, imgd

@app.route("/start_session", methods=["POST"])
def start_session():
    payload = request.get_json(silent=True) or {}
    session = payload.get("session", f"session_{int(time.time())}")
    d, _ = ensure_session_dir(session)
    csv_path = os.path.join(d, "labels.csv")
    if not os.path.exists(csv_path):
        with open(csv_path, "w", newline="") as f:
            csv.writer(f).writerow(["filename", "action", "timestamp", "meta"])
    return jsonify({"session": session}), 201

@app.route("/label", methods=["POST"])
def label():
    if "frame" not in request.files:
        return jsonify({"error": "no frame"}), 400
    session = request.form.get("session")
    if not session:
        return jsonify({"error": "no session"}), 400
    action = request.form.get("action", "unknown")
    ts = request.form.get("timestamp", str(time.time()))
    meta = request.form.get("meta", "")

    d, imgd = ensure_session_dir(session)
    img_file = request.files["frame"]
    fname = f"frame_{int(float(ts)*1000)}.jpg"
    path = os.path.join(imgd, fname)

    img = Image.open(io.BytesIO(img_file.read())).convert("RGB")
    img.save(path, quality=85)

    with open(os.path.join(d, "labels.csv"), "a", newline="") as f:
        csv.writer(f).writerow([os.path.join("images", fname), action, ts, meta])

    return jsonify({"saved": fname}), 201
if __name__ == "__main__":
    import os
    os.makedirs(DATA_DIR, exist_ok=True)
    app.run(host="127.0.0.1", port=5055, debug=False)
