from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import tensorflow as tf
import tf_keras
import cv2
import os
import shutil
import json
import requests
import datetime

app = FastAPI(title="EyeCare AI API")

# --- 🛡️ CORS FIX (Allows UI to talk to API) ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = "retinal_final_boss.h5"
MODEL_URL = "https://www.dropbox.com/scl/fi/ruipg8kbuu435c0l73rfp/retinal_disease_model_v2.h5?rlkey=alk3qd9neodv1dehflhej0fcy&st=o71mrala&dl=1"

def download_model():
    if not os.path.exists(MODEL_PATH) or os.path.getsize(MODEL_PATH) < 10000:
        try:
            r = requests.get(MODEL_URL, stream=True)
            with open(MODEL_PATH, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192): f.write(chunk)
        except: pass

download_model()
model = None
classes = []
try:
    with open('class_names.json', 'r') as f: classes = json.load(f)
    model = tf_keras.models.load_model(MODEL_PATH, compile=False)
except: pass

def validate_fundus_image(img_bgr):
    if img_bgr is None:
        return False, "Could not read image file."

    # Check for bright white/document/logo backgrounds
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    white_pixel_ratio = np.sum(gray > 240) / gray.size
    if white_pixel_ratio > 0.35:
        return False, "Invalid Image: Non-retinal image or logo detected. Please upload a standard eye fundus photograph."

    # Check color dominance (Fundus should have dominant red/orange tones)
    r_val = np.mean(img_bgr[:, :, 2]) # Red in BGR
    b_val = np.mean(img_bgr[:, :, 0]) # Blue in BGR
    if r_val < b_val * 0.95:
        return False, "Invalid Image: Image lacks retinal color profile. Please upload a circular retinal fundus scan."

    return True, "Valid"

@app.post("/analyze/")
async def analyze_eye(file: UploadFile = File(...)):
    if model is None: raise HTTPException(status_code=503, detail="Brain loading...")
    temp_path = f"temp_{file.filename}"
    with open(temp_path, "wb") as buffer: shutil.copyfileobj(file.file, buffer)
    try:
        orig = cv2.imread(temp_path)
        is_valid, err_msg = validate_fundus_image(orig)
        if not is_valid:
            raise HTTPException(status_code=400, detail=err_msg)

        img_res = cv2.resize(orig, (224, 224))
        input_batch = np.expand_dims(tf_keras.applications.efficientnet.preprocess_input(img_res.astype(np.float32)), 0)
        preds = model.predict(input_batch)
        idx = np.argmax(preds[0])
        confidence = float(preds[0][idx])

        condition = classes[idx].title()
        warning = None
        if confidence < 0.50:
            condition = "Uncertain / Non-Diagnostic"
            warning = "Low confidence detection (<50%). Image may not be a valid retinal fundus scan or requires specialist review."

        return {
            "condition": condition,
            "confidence": f"{confidence:.2%}",
            "warning": warning
        }
    finally:
        if os.path.exists(temp_path): os.remove(temp_path)
        import gc
        gc.collect()

@app.get("/")
def home():
    return {"service": "EyeCare AI API", "status": "Online", "endpoint": "/analyze/"}

@app.get("/ping")
def ping():
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
