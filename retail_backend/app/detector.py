import cv2
import os
from ultralytics import YOLO

# ===== Load Model =====
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "retail.pt")

model = YOLO(MODEL_PATH)

# Ensure outputs folder exists
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ================= IMAGE DETECTION =================
def detect_image(image_path):
    image = cv2.imread(image_path)

    if image is None:
        return None, 0

    results = model(image, conf=0.4, iou=0.7, imgsz=768)

    total_detections = 0

    for r in results:
        if r.boxes is None:
            continue

        for box in r.boxes:
            conf = float(box.conf[0])
            if conf < 0.4:
                continue

            cls = int(box.cls[0])
            label = model.names[cls]

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            total_detections += 1

            # Draw box
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 3)

            text = f"{label} {conf:.2f}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            thickness = 2

            (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
            text_y = y1 - 10 if y1 - 10 > th else y1 + th + 10

            cv2.rectangle(
                image,
                (x1, text_y - th - 4),
                (x1 + tw + 6, text_y + 4),
                (0, 255, 0),
                -1
            )

            cv2.putText(
                image,
                text,
                (x1 + 3, text_y),
                font,
                font_scale,
                (0, 0, 0),
                thickness
            )

    filename = os.path.basename(image_path)
    name, ext = os.path.splitext(filename)
    output_filename = f"{name}_output{ext}"
    output_path = os.path.join(OUTPUT_DIR, output_filename)

    cv2.imwrite(output_path, image)

    return output_filename, total_detections


# ================= VIDEO DETECTION =================
def detect_video(video_path):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        return None, 0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25

    filename = os.path.basename(video_path)
    name, ext = os.path.splitext(filename)
    output_filename = f"{name}_output{ext}"
    output_path = os.path.join(OUTPUT_DIR, output_filename)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    total_detections = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, conf=0.3, iou=0.6, imgsz=768)

        for r in results:
            if r.boxes is None:
                continue

            for box in r.boxes:
                conf = float(box.conf[0])
                if conf < 0.3:
                    continue

                cls = int(box.cls[0])
                label = model.names[cls]

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                total_detections += 1

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)

                text = f"{label} {conf:.2f}"
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.6
                thickness = 2

                (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
                text_y = y1 - 10 if y1 - 10 > th else y1 + th + 10

                cv2.rectangle(
                    frame,
                    (x1, text_y - th - 4),
                    (x1 + tw + 6, text_y + 4),
                    (0, 255, 0),
                    -1
                )

                cv2.putText(
                    frame,
                    text,
                    (x1 + 3, text_y),
                    font,
                    font_scale,
                    (0, 0, 0),
                    thickness
                )

        out.write(frame)

    cap.release()
    out.release()

    return output_filename, total_detections
