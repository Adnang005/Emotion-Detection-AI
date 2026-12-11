# Emotion-Detection-AI

A real-time emotion detection application built with **Python** and **OpenCV**. It reads your webcam, finds faces with OpenCV's Haar cascade detector, and classifies each face's expression with a pre-trained **FER+ ONNX** neural network.

Developed as an AI internship project for **Crixsoft Solution**.

## Why this version?

- **No TensorFlow or Keras.** The model runs through OpenCV's built-in `cv2.dnn` module, so there are no heavy framework or compiler installation problems, and it works on recent Python versions, including 3.14.
- **No fake results.** There is no random or simulated fallback. If a model file can't be loaded, the program stops and tells you why instead of showing made-up output.
- **Automatic setup.** Required model files are downloaded on first run.

## Features

- Real-time face detection from a webcam
- Classification into 8 emotions
- Multiple faces at the same time
- Colour-coded bounding box, emotion label and confidence percentage
- Confidence bar under each face
- Live face counter
- Screenshot capture with a key press
- Mirrored (selfie-style) preview
- Local processing: no video is uploaded anywhere

## Detected emotions

| Emotion | Box colour |
|---|---|
| Neutral | Grey |
| Happy | Green |
| Surprise | Yellow |
| Sad | Blue |
| Angry | Red |
| Disgust | Spring green |
| Fear | Magenta |
| Contempt | Purple |

## How it works

```
Webcam frame
     │
     ▼
Flip horizontally (mirror view)
     │
     ▼
Convert to grayscale ──► Haar cascade face detector ──► face boxes
                                                            │
                              for each detected face        ▼
                      crop face ► grayscale ► resize 64×64 ► FER+ ONNX model
                                                            │
                                         softmax ► best class + confidence
                                                            │
                                                            ▼
                    draw box, label, confidence bar ► show window
```

1. **Face detection:** `cv2.CascadeClassifier` with `haarcascade_frontalface_default.xml` (`scaleFactor=1.1`, `minNeighbors=5`, minimum face size 60×60 px).
2. **Preprocessing:** the face crop is converted to grayscale and resized to **64×64**, then shaped as `(1, 1, 64, 64)` float32. This is the input the FER+ model expects.
3. **Inference:** `cv2.dnn.readNetFromONNX` loads `emotion-ferplus-8.onnx` and runs a forward pass.
4. **Post-processing:** the 8 raw scores go through softmax. The highest probability becomes the predicted emotion, and its probability is shown as the confidence.

## Requirements

- Python 3.8+
- A working webcam
- Internet connection on the **first run** (to download the model files)

Python packages (see `requirements.txt`):

```
opencv-python
numpy
```

## Installation

```bash
git clone https://github.com/<your-username>/emotion-detection-ai.git
cd emotion-detection-ai

# optional but recommended
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
```

## Usage

```bash
python P1_Face_Detection.py
```

On first run the program creates a `models/` folder and downloads:

| File | Purpose |
|---|---|
| `haarcascade_frontalface_default.xml` | Face detector |
| `emotion-ferplus-8.onnx` | Emotion classification model |

Later runs reuse these files and start immediately.

### Controls

| Key | Action |
|---|---|
| `q` | Quit |
| `s` | Save a screenshot as `screenshot_YYYYMMDD_HHMMSS.png` (in the folder you ran the command from) |

## Project structure

```
emotion-detection-ai/
├── P1_Face_Detection.py     # main application
├── requirements.txt
├── README.md
├── .gitignore
└── models/                  # created automatically on first run
    ├── haarcascade_frontalface_default.xml
    └── emotion-ferplus-8.onnx
```

## Code overview

| Part | Description |
|---|---|
| **Config** | Paths, download URLs, emotion labels (in the exact order the model outputs them) and box colours |
| `download_file()` | Downloads a file if it is missing or smaller than 1 KB, and checks the result is not truncated |
| `ensure_setup()` | Downloads both model files; if that fails it prints manual-download instructions and exits |
| `FaceDetector` | Wraps the Haar cascade; `detect(frame)` returns face rectangles |
| `EmotionDetector` | Wraps the ONNX network; `predict(face)` returns `(label, confidence %)` |
| `main()` | Opens the camera, runs the detect, predict and draw loop, and handles key presses |

> **Do not reorder the `EMOTIONS` list.** The model outputs scores in a fixed order (Neutral, Happy, Surprise, Sad, Angry, Disgust, Fear, Contempt), and changing it will mislabel every prediction.

## Troubleshooting

| Problem | What to try |
|---|---|
| `Camera not found.` | Close other apps using the webcam, check OS camera permissions, or change `cv2.VideoCapture(0)` to `1` for a second camera |
| Download fails | Check your connection, or download the two files manually from the URLs printed in the error message and place them in `models/` |
| `Failed to load the ONNX emotion model.` | Delete `models/emotion-ferplus-8.onnx` and run again to re-download it. Make sure you have OpenCV 4.x. |
| No box around my face | Face the camera, improve the lighting and move closer. The detector needs a face of at least 60×60 px. |
| Window doesn't open on a server | `cv2.imshow` needs a display. Run this on a desktop machine. |

## Limitations

- **Frontal faces only.** Haar cascades struggle with side profiles, tilted heads, masks and strong shadows.
- **Expression is not emotion.** The model reads facial expressions only. It cannot know how someone actually feels.
- **Accuracy varies.** Results depend on lighting, camera quality, face angle and the individual. Models trained on public datasets can be less accurate for some groups of people.
- **No smoothing.** Predictions are made per frame, so labels can flicker between similar emotions.
- Uses only the first camera (index 0).
- Not suitable for any decision about people (hiring, security, grading and so on).

## Privacy

All processing happens locally on your machine. Frames are never sent anywhere or stored, except when you press `s` to save a screenshot.

## Future improvements

- [ ] Smooth predictions over several frames
- [ ] Show the full probability distribution for each emotion
- [ ] Use a more robust face detector (e.g. an OpenCV DNN or YuNet detector)
- [ ] Analyse images and video files, not just the webcam
- [ ] Log emotion statistics to CSV
- [ ] Command-line options (camera index, confidence threshold)

## Credits

- [OpenCV](https://opencv.org/) for the face detector and DNN inference
- FER+ emotion model from the [ONNX Model Zoo](https://github.com/onnx/models)
- Crixsoft Solution AI Internship Program

## Author

Your Name: https://github.com/Adnang005
