# train_model.py
import os
import sys
import cv2
import numpy as np
from utils import ensure_dir, labels_save

def resource_path(relative_path: str) -> str:
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)

DATASET_DIR = resource_path("dataset")
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "trainer.yml")
LABELS_PATH = os.path.join(MODEL_DIR, "labels.pkl")
IMAGE_SIZE = (200, 200)

def prepare_training_data(dataset_path=DATASET_DIR):
    faces = []
    labels = []
    label_map = {}      # name -> id
    current_id = 0

    if not os.path.exists(dataset_path):
        print(f"[ERROR] Dataset folder '{dataset_path}' not found. Please run register_face.py to collect data.")
        return faces, labels, label_map

    for person_name in sorted(os.listdir(dataset_path)):
        person_folder = os.path.join(dataset_path, person_name)
        if not os.path.isdir(person_folder):
            continue

        label_map[person_name] = current_id
        label_id = current_id
        current_id += 1

        for img_name in os.listdir(person_folder):
            img_path = os.path.join(person_folder, img_name)

            try:
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue

                resized = cv2.resize(img, IMAGE_SIZE)
                faces.append(resized)
                labels.append(label_id)

            except Exception as e:
                print("Skipping", img_path, "error:", e)

    return faces, labels, label_map

def train_and_save():
    ensure_dir(MODEL_DIR)

    faces, labels, label_map = prepare_training_data()
    if not faces:
        print("[ERROR] No images found to train.")
        return

    if not hasattr(cv2, "face"):
        print("[ERROR] cv2.face module missing. Install opencv-contrib-python.")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()

    print("[INFO] Training LBPH model...")
    recognizer.train(faces, np.array(labels))

    recognizer.save(MODEL_PATH)
    labels_save(LABELS_PATH, label_map)

    print("[INFO] Training complete.")
    print("[INFO] Model saved:", MODEL_PATH)
    print("[INFO] Labels saved:", LABELS_PATH)
    print("[INFO] Label map:", label_map)

if __name__ == "__main__":
    train_and_save()
