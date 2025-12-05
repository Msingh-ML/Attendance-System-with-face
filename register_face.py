# register_face.py
"""
Interactive registration + verification script.

Behavior:
- Run without args (or double-click exe): asks for name, then verifies if samples exist or captures new images.
- Run with a name argument: python register_face.py "Manish Kumar" -> tries verify/register depending on existing samples.

Important: When bundling with PyInstaller include haarcascades and dataset/models using --add-data.
"""

import os
import sys
import traceback
import cv2
import numpy as np
from utils import ensure_dir

def resource_path(relative_path: str) -> str:
    """Return absolute path to resource, works for dev and PyInstaller."""
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)

# resource-aware paths
CASCADE_PATH = resource_path(os.path.join("haarcascades", "haarcascade_frontalface_default.xml"))
DATASET_DIR = resource_path("dataset")
IMAGE_SIZE = (200, 200)
CAPTURE_COUNT = 50        # default capture count for registration
MIN_IMAGES_FOR_VERIFY = 5 # minimum stored images to attempt verification
VERIFY_TRIES = 8          # number of frames to check during verification
MAX_CONFIDENCE_ALLOWED = 70.0  # LBPH: lower is better (tune after experiments)


def capture_images(name: str, capture_count: int = CAPTURE_COUNT):
    name = name.strip().replace(" ", "_")
    person_dir = os.path.join(DATASET_DIR, name)
    ensure_dir(person_dir)

    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    if face_cascade.empty():
        print(f"[ERROR] Could not load Haar cascade from: {CASCADE_PATH}")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        return

    print(f"[INFO] Capturing images for '{name}'. Press 'q' to quit early.")
    count = len([f for f in os.listdir(person_dir) if f.lower().endswith(".jpg")]) if os.path.exists(person_dir) else 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to read from webcam.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        for (x, y, w, h) in faces:
            face = gray[y:y+h, x:x+w]
            try:
                resized = cv2.resize(face, IMAGE_SIZE)
            except Exception:
                continue

            img_path = os.path.join(person_dir, f"{name}_{count:03d}.jpg")
            cv2.imwrite(img_path, resized)
            count += 1

            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, f"{count}/{capture_count}", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("Register Face - Press q to quit", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("[INFO] Capture interrupted by user.")
            break
        if count >= capture_count:
            print("[INFO] Image capture complete.")
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"[INFO] {count} images saved in: {person_dir}")


def load_images_for_name(name: str):
    person_dir = os.path.join(DATASET_DIR, name)
    imgs = []
    if not os.path.exists(person_dir):
        return imgs
    for f in sorted(os.listdir(person_dir)):
        if not f.lower().endswith(".jpg"):
            continue
        path = os.path.join(person_dir, f)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        try:
            img_resized = cv2.resize(img, IMAGE_SIZE)
            imgs.append(img_resized)
        except Exception:
            continue
    return imgs


def verify_face(name: str):
    # Ensure LBPH available
    if not hasattr(cv2, "face"):
        print("[ERROR] cv2.face (LBPH) not available. Install opencv-contrib-python in Python 3.10/3.11 venv.")
        return False

    imgs = load_images_for_name(name)
    if len(imgs) < MIN_IMAGES_FOR_VERIFY:
        print(f"[WARN] Not enough stored images to verify (found {len(imgs)}). Need at least {MIN_IMAGES_FOR_VERIFY}.")
        return False

    labels = np.zeros(len(imgs), dtype=np.int32)
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(imgs, labels)

    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    if face_cascade.empty():
        print(f"[ERROR] Could not load Haar cascade from: {CASCADE_PATH}")
        return False

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam for verification.")
        return False

    print(f"[INFO] Starting verification for '{name}'. Please look at the camera...")
    pass_count = 0
    attempts = 0

    while attempts < VERIFY_TRIES:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60,60))

        display_text = "No face"
        color = (0, 0, 255)

        if len(faces) > 0:
            faces = sorted(faces, key=lambda r: r[2]*r[3], reverse=True)
            (x, y, w, h) = faces[0]
            face_img = gray[y:y+h, x:x+w]
            try:
                face_resized = cv2.resize(face_img, IMAGE_SIZE)
            except Exception:
                attempts += 1
                continue

            label_id, confidence = recognizer.predict(face_resized)
            if confidence <= MAX_CONFIDENCE_ALLOWED:
                pass_count += 1
                display_text = f"Verified ({confidence:.1f})"
                color = (0, 255, 0)
            else:
                display_text = f"Not match ({confidence:.1f})"
                color = (0, 0, 255)

            attempts += 1
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        else:
            attempts += 1

        cv2.putText(frame, display_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        cv2.imshow("Verification - Press q to cancel", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("[INFO] Verification cancelled by user.")
            break

    cap.release()
    cv2.destroyAllWindows()

    if pass_count >= max(1, VERIFY_TRIES // 2):
        print(f"[SUCCESS] Verification passed for '{name}' ({pass_count}/{attempts} good frames).")
        return True
    else:
        print(f"[FAIL] Verification failed for '{name}' ({pass_count}/{attempts} good frames).")
        return False


def main_interactive():
    try:
        name = input("Enter your name: ").strip()
    except Exception:
        # In case input() is not available (non-console build), exit gracefully
        print("[ERROR] No interactive console available. Run from terminal or build with --console.")
        return

    if not name:
        print("No name entered. Exiting.")
        return

    key = name.replace(" ", "_")
    imgs = load_images_for_name(key)
    if len(imgs) >= MIN_IMAGES_FOR_VERIFY:
        verified = verify_face(key)
        if verified:
            print("[INFO] You are verified. Exiting.")
            return
        else:
            print("[INFO] Verification failed. You can re-register or try again.")
            resp = input("Do you want to (r)eregister / (c)apture new images? [r/c/N]: ").strip().lower()
            if resp in ("r", "c"):
                capture_images(name, capture_count=CAPTURE_COUNT)
            else:
                print("Exiting.")
                return
    else:
        print(f"[INFO] No registration found for '{name}'. Starting capture to register.")
        capture_images(name, capture_count=CAPTURE_COUNT)


if __name__ == "__main__":
    try:
        if len(sys.argv) >= 2 and sys.argv[1].strip():
            provided_name = sys.argv[1].strip()
            imgs = load_images_for_name(provided_name.replace(" ", "_"))
            if len(imgs) >= MIN_IMAGES_FOR_VERIFY:
                ok = verify_face(provided_name.replace(" ", "_"))
                if not ok:
                    print("[INFO] Verification failed or cancelled. You may re-run to register.")
            else:
                capture_images(provided_name, capture_count=CAPTURE_COUNT)
        else:
            main_interactive()
    except Exception:
        # write traceback to a visible log near exe/cwd
        try:
            app_dir = os.path.dirname(os.path.abspath(sys.argv[0])) or "."
            log_path = os.path.join(app_dir, "register_face_error.log")
            with open(log_path, "w") as f:
                f.write(traceback.format_exc())
        except Exception:
            pass
        # re-raise so console shows it during debugging builds
        raise
