from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import os
from app.detector import detect_image, detect_video

app = FastAPI()

# ===== CORS =====
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ===== Paths =====
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "outputs")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ===== Static Mount =====
app.mount("/outputs", StaticFiles(directory=OUTPUT_FOLDER), name="outputs")


# ===== Root =====
@app.get("/")
def root():
    return {"message": "Retail YOLO API Running 🚀"}


# ================= IMAGE =================
@app.post("/detect-image")
async def detect_image_api(file: UploadFile = File(...)):
    input_path = os.path.join(UPLOAD_FOLDER, file.filename)

    with open(input_path, "wb") as f:
        f.write(await file.read())

    output_filename, total = detect_image(input_path)

    return {
        "image_url": f"http://127.0.0.1:8000/outputs/{output_filename}",
        "total_detections": total
    }


# ================= VIDEO =================
@app.post("/detect-video")
async def detect_video_api(file: UploadFile = File(...)):
    input_path = os.path.join(UPLOAD_FOLDER, file.filename)

    with open(input_path, "wb") as f:
        f.write(await file.read())

    output_filename, total = detect_video(input_path)

    return {
        "video_url": f"http://127.0.0.1:8000/outputs/{output_filename}",
        "total_detections": total
    }
