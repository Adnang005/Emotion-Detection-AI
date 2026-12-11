"""
Emotion Detection using AI
Crixsoft Solution - AI Internship Project

Uses OpenCV's built-in face detector + a real pre-trained ONNX CNN
(Emotion FER+ model) for emotion classification.

Why this version: it does NOT use TensorFlow/Keras, so it works on any
Python version (including 3.14) without the numpy/compiler install
problems those libraries currently have. There is also no random/fake
fallback here -- if the model can't load, the program stops and tells
you clearly, instead of showing made-up results.
"""

import cv2
import numpy as np
import os
import sys
import urllib.request
from datetime import datetime

# ============================================
# CONFIG
# ============================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

CASCADE_PATH = os.path.join(MODELS_DIR, "haarcascade_frontalface_default.xml")
ONNX_MODEL_PATH = os.path.join(MODELS_DIR, "emotion-ferplus-8.onnx")

CASCADE_URL = (
    "https://raw.githubusercontent.com/opencv/opencv/master/data/"
    "haarcascades/haarcascade_frontalface_default.xml"
)
# Hugging Face mirror of the ONNX Model Zoo's Emotion FER+ model
ONNX_MODEL_URL = (
    "https://huggingface.co/onnxmodelzoo/emotion-ferplus-8/resolve/main/"
    "emotion-ferplus-8.onnx"
)

# Label order required by this specific model (do not reorder)
EMOTIONS = ["Neutral", "Happy", "Surprise", "Sad", "Angry", "Disgust", "Fear", "Contempt"]

COLORS = {
    "Happy": (0, 255, 0),
    "Sad": (255, 0, 0),
    "Angry": (0, 0, 255),
    "Surprise": (0, 255, 255),
    "Fear": (255, 0, 255),
    "Disgust": (0, 255, 128),
    "Contempt": (128, 0, 255),
    "Neutral": (200, 200, 200),
}


# ============================================
# SETUP: DOWNLOAD REQUIRED FILES
# ============================================

def download_file(url, filepath, label):
    if os.path.exists(filepath) and os.path.getsize(filepath) > 1000:
        return True
    print(f"Downloading {label}...")
    try:
        urllib.request.urlretrieve(url, filepath)
        if os.path.getsize(filepath) < 1000:
            print(f"Download of {label} looks incomplete/corrupted.")
            return False
        print(f"Downloaded {label}")
        return True
    except Exception as e:
        print(f"Failed to download {label}: {e}")
        return False


def ensure_setup():
    ok_cascade = download_file(CASCADE_URL, CASCADE_PATH, "face detector (Haar cascade)")
    ok_model = download_file(ONNX_MODEL_URL, ONNX_MODEL_PATH, "emotion model (ONNX)")

    if not ok_cascade or not ok_model:
        print(
            "\nCould not download one or more required files automatically.\n"
            "Please download manually and place them in the 'models' folder:\n"
            f"  1) {CASCADE_URL}\n     -> save as: {CASCADE_PATH}\n"
            f"  2) {ONNX_MODEL_URL}\n     -> save as: {ONNX_MODEL_PATH}\n"
        )
        sys.exit(1)


# ============================================
# FACE DETECTOR
# ============================================

class FaceDetector:
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
        if self.face_cascade.empty():
            print("Failed to load face detector cascade file.")
            sys.exit(1)

    def detect(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )
        return faces


# ============================================
# EMOTION DETECTOR (real ONNX model, no simulation)
# ============================================

class EmotionDetector:
    def __init__(self):
        self.net = cv2.dnn.readNetFromONNX(ONNX_MODEL_PATH)
        if self.net.empty():
            print("Failed to load the ONNX emotion model.")
            sys.exit(1)
        self.emotions = EMOTIONS

    @staticmethod
    def _softmax(x):
        e_x = np.exp(x - np.max(x))
        return e_x / e_x.sum()

    def predict(self, face_bgr):
        """Predict emotion from a cropped face image. Returns (label, confidence%)."""
        gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (64, 64))  # this model expects 64x64 grayscale input

        blob = gray.astype("float32").reshape(1, 1, 64, 64)
        self.net.setInput(blob)
        raw_output = self.net.forward().flatten()

        probs = self._softmax(raw_output)
        idx = int(np.argmax(probs))
        confidence = float(probs[idx] * 100)
        return self.emotions[idx], confidence


# ============================================
# MAIN APPLICATION
# ============================================

def main():
    print("=" * 50)
    print("EMOTION DETECTION AI")
    print("=" * 50)

    ensure_setup()

    face_detector = FaceDetector()
    emotion_detector = EmotionDetector()
    print("Models loaded successfully.\n")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Camera not found.")
        return

    print("Controls: 'q' quit | 's' screenshot")
    print("=" * 50 + "\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        faces = face_detector.detect(frame)

        for (x, y, w, h) in faces:
            face_roi = frame[y:y + h, x:x + w]
            if face_roi.size == 0:
                continue

            emotion, confidence = emotion_detector.predict(face_roi)
            color = COLORS.get(emotion, (200, 200, 200))

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            label = f"{emotion} ({confidence:.0f}%)"
            cv2.putText(frame, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            bar_x, bar_y, bar_w, bar_h = x, y + h + 10, w, 8
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 50, 50), -1)
            fill_w = int(confidence / 100 * bar_w)
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), color, -1)

        cv2.putText(frame, f"Faces: {len(faces)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow("Emotion Detection AI", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"screenshot_{timestamp}.png"
            cv2.imwrite(filename, frame)
            print(f"Screenshot saved: {filename}")

    cap.release()
    cv2.destroyAllWindows()
    print("\nApplication closed.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()