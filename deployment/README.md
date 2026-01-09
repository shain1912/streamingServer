# Render Deployment Plan

실제 서비스 배포를 위해서는 **로컬(Local)**과 **클라우드(Cloud)**의 통신 구조를 변경해야 합니다.
(Render 서버는 내 노트북의 카메라(Localhost)에 접속할 수 없기 때문입니다.)

## 1. 아키텍처 변경
- **기존 (Pull 방식)**: Receiver가 `http://localhost:8001` 접속해서 영상 가져옴 (❌ 클라우드 불가)
- **변경 (Push 방식)**: Local Client가 `https://my-render-app.onrender.com/predict` 로 이미지를 **전송** (✅ 가능)

## 2. 파일 구성 (`deployment/` 폴더 생성)
1. **`main.py` (Cloud Server)**
   - FastAPI 앱.
   - `POST /predict`: 이미지를 받아 YOLO 추론 후 결과 반환 (JSON).
   - Render에서 이 파일을 실행합니다.
   
2. **`client.py` (Local Device)**
   - 웹캠 실행.
   - **5 FPS**로 샘플링하여 Cloud Server로 이미지 전송 (`requests.post`).
   - 결과(JSON)를 받아 화면에 표시.

3. **`requirements.txt` (For Render)**
   - `fastapi`, `uvicorn`, `ultralytics`, `python-multipart` 등 필요.
   - `opencv-python-headless` (서버용 OpenCV).

## 3. 배포 순서
1. `deployment/` 폴더의 파일들을 GitHub에 Push.
2. Render.com에서 "Web Service" 생성.
3. Root Directory: `.` (또는 `deployment` 설정 가능하지만 루트 권장)
4. Build Command: `pip install -r deployment/requirements.txt`
5. Start Command: `uvicorn deployment.main:app --host 0.0.0.0 --port $PORT`
