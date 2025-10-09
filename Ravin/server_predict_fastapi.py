# server_predict_fastapi.py
# FastAPI prediction server that supports:
#  - fastai .pkl (exported learner)
#  - PyTorch .pth/.pt (dict with {"model_state", "actions" or "label2idx"})
#
# POST /predict (multipart): frame=<image bytes>
#   -> {"action": "...", "index": int, "confidence": float}
#
# GET /health -> {"status":"ok","actions":[...]}

import io
import argparse
from pathlib import Path
from typing import List, Optional

import uvicorn
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse

# ---- fastai for .pkl ----
from fastai.vision.all import load_learner, PILImage

# ---- torch + tv for .pth/.pt ----
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image

DEFAULT_ACTIONS = [
    "straight","left","right","accelerate","brake",
    "left+accelerate","right+accelerate","left+brake","right+brake"
]

def build_app(model_path: Path, arch: str = "resnet34", img_size: int = 128, crop_bottom: float = 0.40) -> FastAPI:
    app = FastAPI(title="TMNF Prediction Server")
    state = {"kind": None, "actions": None, "learn": None, "torch": None}

    # --------- Torch pipeline (for .pth/.pt) ----------
    class TorchPipeline:
        def __init__(self, ckpt_path: Path, arch: str, actions: List[str], img_size: int, crop_bottom: float):
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.actions = actions
            # model
            arch_map = {"resnet18": models.resnet18, "resnet34": models.resnet34, "resnet50": models.resnet50}
            Model = arch_map.get(arch.lower(), models.resnet34)
            self.model = Model(weights=None)
            self.model.fc = nn.Linear(self.model.fc.in_features, len(actions))
            ckpt = torch.load(ckpt_path, map_location=self.device)
            self.model.load_state_dict(ckpt["model_state"])
            self.model.to(self.device).eval()
            # transforms
            self.img_size = img_size
            self.crop_bottom = crop_bottom
            self.t = T.Compose([
                T.Resize((img_size + 16, img_size + 16)),
                T.CenterCrop(img_size),
                T.ToTensor()
            ])

        def _preprocess_bgr(self, frame_bgr) -> torch.Tensor:
            # crop bottom region (like training)
            import cv2, numpy as np
            h, w = frame_bgr.shape[:2]
            y0 = int(h * self.crop_bottom)
            roi = frame_bgr[y0:, :]
            rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            x = self.t(img).unsqueeze(0).to(self.device)
            return x

        def predict_pil(self, pil_img: Image.Image):
            # PIL image path for uploads from client (already PIL)
            img = pil_img.resize((self.img_size, self.img_size), Image.BILINEAR)
            x = self.t(img).unsqueeze(0).to(self.device)
            with torch.no_grad():
                logits = self.model(x)
                probs = torch.softmax(logits, dim=1)[0]
            idx = int(probs.argmax().item())
            conf = float(probs[idx].item())
            return idx, conf

    @app.on_event("startup")
    def _startup():
        mp = model_path
        if not mp.exists():
            raise FileNotFoundError(f"Model file not found: {mp.resolve()}")

        suffix = mp.suffix.lower()
        if suffix == ".pkl":
            # fastai learner
            learn = load_learner(mp)
            actions = list(learn.dls.vocab)
            state["kind"] = "fastai"
            state["learn"] = learn
            state["actions"] = actions
            print("[INFO] Loaded fastai learner:", mp)
            print("[INFO] Actions:", actions)
        else:
            # torch checkpoint (.pth/.pt) with "model_state" and "actions" or "label2idx"
            ckpt = torch.load(mp, map_location="cpu")
            actions: Optional[List[str]] = None
            if "actions" in ckpt and ckpt["actions"]:
                actions = list(ckpt["actions"])
            elif "label2idx" in ckpt and ckpt["label2idx"]:
                # sort by index to recover class order
                actions = [k for k,_ in sorted(ckpt["label2idx"].items(), key=lambda kv: kv[1])]
            else:
                actions = DEFAULT_ACTIONS  # fallback

            pipe = TorchPipeline(mp, arch=arch, actions=actions, img_size=img_size, crop_bottom=crop_bottom)
            state["kind"] = "torch"
            state["torch"] = pipe
            state["actions"] = actions
            print("[INFO] Loaded torch checkpoint:", mp)
            print("[INFO] Actions:", actions)
            print("[INFO] Arch:", arch, "| img_size:", img_size, "| crop_bottom:", crop_bottom)

    @app.get("/health")
    def health():
        return {"status": "ok", "kind": state["kind"], "actions": state.get("actions", [])}

    @app.post("/predict")
    async def predict(frame: UploadFile = File(...)):
        try:
            raw = await frame.read()
            # try PIL (compatible with fastai & our torch pipe)
            pil = PILImage.create(io.BytesIO(raw))  # fastai's PIL wrapper is still a PIL.Image underneath

            if state["kind"] == "fastai":
                learn = state["learn"]
                lbl, idx, probs = learn.predict(pil)
                idx = int(idx)
                conf = float(probs[idx].item())
                action = str(lbl)
                return {"action": action, "index": idx, "confidence": conf}

            elif state["kind"] == "torch":
                pipe: TorchPipeline = state["torch"]
                idx, conf = pipe.predict_pil(pil)
                action = state["actions"][idx]
                return {"action": action, "index": idx, "confidence": conf}

            else:
                return JSONResponse({"error": "Model not loaded"}, status_code=500)

        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=400)

    return app

def parse_args():
    p = argparse.ArgumentParser(description="TMNF Prediction Server")
    p.add_argument("--model", type=str, default=str(Path("models")/"fastai_cloning.pkl"),
                   help="Path to fastai .pkl OR torch .pth/.pt")
    p.add_argument("--arch", type=str, default="resnet34",
                   help="(Torch ckpt only) resnet18|resnet34|resnet50")
    p.add_argument("--img_size", type=int, default=128, help="(Torch ckpt only) input size")
    p.add_argument("--crop_bottom", type=float, default=0.40,
                   help="(Torch ckpt only) fraction from top to crop (0..1), e.g., 0.40 keeps bottom 60%")
    p.add_argument("--host", type=str, default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    app = build_app(Path(args.model), arch=args.arch, img_size=args.img_size, crop_bottom=args.crop_bottom)
    uvicorn.run(app, host=args.host, port=args.port)
