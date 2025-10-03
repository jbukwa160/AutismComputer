# server_predict_fastapi.py
# FastAPI server that loads a fastai Learner (.pkl) and exposes /predict
# POST multipart/form-data: frame=<image bytes>
# Response: {"action": "<label>", "index": int, "confidence": float}

import io, uvicorn
from pathlib import Path
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from fastai.vision.all import *

MODEL_PATH = Path("models/fastai_cloning.pkl")  # <- adjust if needed

app = FastAPI(title="TMNF FastAI Inference Server")
learn = None
actions = None

@app.on_event("startup")
def _load_model():
    global learn, actions
    learn = load_learner(MODEL_PATH)
    actions = list(learn.dls.vocab)
    print("[INFO] Loaded model:", MODEL_PATH)
    print("[INFO] Actions/vocab:", actions)

@app.get("/health")
def health():
    return {"status": "ok", "actions": actions}

@app.post("/predict")
async def predict(frame: UploadFile = File(...)):
    try:
        raw = await frame.read()
        pil = PILImage.create(io.BytesIO(raw))  # fastai PIL wrapper
        # predict -> (label, index, tensor of probs)
        lbl, idx, probs = learn.predict(pil)
        idx = int(idx)
        conf = float(probs[idx].item())
        return JSONResponse({"action": str(lbl), "index": idx, "confidence": conf})
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)

if __name__ == "__main__":
    # Run with: python server_predict_fastapi.py
    # or: uvicorn server_predict_fastapi:app --host 0.0.0.0 --port 8000
    uvicorn.run(app, host="0.0.0.0", port=8000)
