import os
import cv2
import numpy as np
import time
from fastapi import FastAPI, File, UploadFile
from ultralytics import YOLO
from supabase import create_client, Client
from dotenv import load_dotenv

# Initialize FastAPI
app = FastAPI()

# --- Environment Setup ---
# 1. Load .env only if not in PRODUCTION (or explicit DEBUG mode)
#    Render sets environment variables automatically, so .env is for local dev.
env_mode = os.getenv("ENV", "DEBUG") # Default to DEBUG if not set

if env_mode == "DEBUG":
    print("[INFO] Running in DEBUG mode. Loading .env file...")
    load_dotenv() # Load variables from .env
else:
    print("[INFO] Running in PRODUCTION mode.")

# Initialize Supabase
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

supabase: Client = None
if SUPABASE_URL and SUPABASE_KEY:
    try:
        supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
        print(f"[INFO] Supabase Connected ({env_mode} Mode)")
    except Exception as e:
        print(f"[ERROR] Supabase Connection Failed: {e}")
else:
    print("[WARNING] Supabase credentials not found. DB logging disabled.")

# Load Model once (Global)
print("[INFO] Loading YOLO Model...")
model = YOLO("yolo11n.pt") 

@app.get("/")
def health_check():
    return {"status": "ok", "message": "Inference Server is running"}

@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    # 1. Read Image
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # 2. Inference
    results = model(frame)[0]
    
    # 3. Parse Results
    detections = []
    class_ids = []
    
    for box in results.boxes:
        xyxy = box.xyxy[0].tolist()
        conf = float(box.conf[0])
        cls = int(box.cls[0])
        class_name = model.names[cls]
        
        detections.append({
            "box": xyxy,
            "confidence": conf,
            "class_id": cls,
            "class_name": class_name
        })
        class_ids.append(cls)

    # 4. Save to Supabase (Async/Background ideally, but simple for now)
    if supabase and len(detections) > 0:
        try:
            data = {
                "timestamp": time.time(),
                "object_count": len(detections),
                "classes": class_ids
            }
            supabase.table("detections").insert(data).execute()
        except Exception as e:
            print(f"[ERROR] DB Insert Failed: {e}")

    return {
        "count": len(detections),
        "detections": detections,
        "timestamp": time.time()
    }

if __name__ == "__main__":
    import uvicorn
    # Local Test: python deployment/main.py
    # Production (Render): uvicorn deployment.main:app
    uvicorn.run(app, host="0.0.0.0", port=8000)
