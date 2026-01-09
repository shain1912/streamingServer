import cv2
import requests
import time
import threading
import supervision as sv
import numpy as np
import os
from dotenv import load_dotenv

# --- CONFIG ---
env_mode = os.getenv("ENV", "DEBUG")
if env_mode == "DEBUG":
    print("[INFO] Loading .env for Client Configuration...")
    load_dotenv()

# Get URL from Env (Default to Localhost)
SERVER_URL = os.getenv("SERVER_URL", "http://127.0.0.1:8000")

def run_client():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Camera error")
        return

    # To visualize using sv, we need to mock detections object or construct it manually
    # But sv.Detections needs specific numpy arrays.
    
    last_inference_time = 0
    inference_interval = 0.5 # Cloud is slower, sending 2 FPS is safer for Free Tier
    
    last_result = [] # Keep last JSON result

    print(f"[INFO] Client started in {env_mode} mode.")
    print(f"[INFO] Target Server: {SERVER_URL}")
    print("[INFO] Press 'q' to quit.")

    while True:
        success, frame = cap.read()
        if not success: break

        # Sampling
        current_time = time.time()
        if current_time - last_inference_time >= inference_interval:
            last_inference_time = current_time
            
            # Encode frame to memory
            _, img_encoded = cv2.imencode('.jpg', frame)
            
            def send_request(image_data):
                nonlocal last_result
                try:
                    files = {"file": ("frame.jpg", image_data, "image/jpeg")}
                    # Ensure URL ends with /predict
                    if not SERVER_URL.endswith("/predict"):
                        url = f"{SERVER_URL.rstrip('/')}/predict"
                    else:
                        url = SERVER_URL
                    
                    resp = requests.post(url, files=files, timeout=5)
                    if resp.status_code == 200:
                        data = resp.json()
                        last_result = data.get("detections", [])
                        # print(f"Detected: {len(last_result)}")
                except Exception as e:
                    print(f"Server Error: {e}")

            # Send in background (don't block UI)
            threading.Thread(target=send_request, args=(img_encoded.tobytes(),)).start()

        # Visualization with Supervision
        if last_result:
            # Parse JSON results into sv.Detections
            xyxy_list = []
            confidence_list = []
            class_id_list = []
            labels = []

            for det in last_result:
                xyxy_list.append(det["box"])
                confidence_list.append(det["confidence"])
                class_id_list.append(det["class_id"])
                labels.append(f"{det['class_name']} {det['confidence']:.2f}")

            if xyxy_list:
                detections = sv.Detections(
                    xyxy=np.array(xyxy_list),
                    confidence=np.array(confidence_list),
                    class_id=np.array(class_id_list)
                )

                # Initialize Annotators (lazy init or global)
                if 'box_annotator' not in locals():
                    box_annotator = sv.BoxAnnotator()
                    label_annotator = sv.LabelAnnotator()

                frame = box_annotator.annotate(frame, detections)
                frame = label_annotator.annotate(frame, detections, labels=labels)

        cv2.imshow("Cloud Inference Client", frame)
        if cv2.waitKey(1) == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_client()
