# take_attendance.py
import os
import sys
import cv2
import csv
import numpy as np
from datetime import datetime
from utils import attendance_filename_for_today, labels_load, ensure_dir

def resource_path(relative_path: str) -> str:
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)

MODEL_PATH = resource_path(os.path.join("models", "trainer.yml"))
LABELS_PATH = resource_path(os.path.join("models", "labels.pkl"))
CASCADE_PATH = resource_path(os.path.join("haarcascades", "haarcascade_frontalface_default.xml"))
IMAGE_SIZE = (200, 200)

MAX_CONFIDENCE_ALLOWED = 70.0
MARK_COOLDOWN_SECONDS = 60 * 30  # mark once every 30 min per student

def load_model():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(LABELS_PATH):
        raise FileNotFoundError("Model or labels not found. Run train_model.py first.")

    if not hasattr(cv2, "face"):
        raise RuntimeError("cv2.face missing. Install: pip install opencv-contrib-python")

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_PATH)

    label_map = labels_load(LABELS_PATH)   # name -> id
    id_to_name = {v: k for k, v in label_map.items()}

    return recognizer, id_to_name

def mark_attendance(name, csv_file):
    ensure_dir(os.path.dirname(csv_file) or ".")
    now = datetime.now()

    with open(csv_file, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([name, now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S")])

def main():
    recognizer, id_to_name = load_model()

    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    if face_cascade.empty():
        raise RuntimeError(f"Failed to load cascade at: {CASCADE_PATH}")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    attendance_file = attendance_filename_for_today()
    print("[INFO] Saving attendance to:", attendance_file)

    last_marked = {}  # name -> timestamp

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5)

        for (x, y, w, h) in faces:
            face_img = gray[y:y+h, x:x+w]
            resized = cv2.resize(face_img, IMAGE_SIZE)

            label_id, confidence = recognizer.predict(resized)

            if confidence <= MAX_CONFIDENCE_ALLOWED and label_id in id_to_name:
                name = id_to_name[label_id]

                now = datetime.now()
                if name not in last_marked or (now - last_marked[name]).total_seconds() > MARK_COOLDOWN_SECONDS:
                    mark_attendance(name, attendance_file)
                    last_marked[name] = now
                    display_text = f"{name} ({confidence:.1f})"
                    color = (0, 255, 0)
                else:
                    display_text = f"{name} (recent)"
                    color = (0, 255, 0)
            else:
                display_text = "Unknown"
                color = (0, 0, 255)

            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, display_text, (x, y-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        cv2.imshow("Attendance System - Press q to exit", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Attendance saved to:", attendance_file)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        # log to file near exe
        try:
            app_dir = os.path.dirname(os.path.abspath(sys.argv[0])) or "."
            with open(os.path.join(app_dir, "take_attendance_error.log"), "w") as f:
                import traceback
                f.write(traceback.format_exc())
        except Exception:
            pass
        raise
