# Doomscroll Alarm

Doomscroll Alarm is a webcam-based Python app that detects poor posture or a phone in view, then interrupts doomscrolling with on‑screen roasts and a punishment video. It uses OpenCV (and optional dlib) for posture tracking plus a YOLOv5 ONNX model for phone detection.

## Features

- Real‑time posture detection (head tilt + eye position)
- Phone detection with a lightweight AI model (YOLOv5 ONNX)
- Instant response: posture OR phone triggers the alarm
- Blurs the phone region when detected
- Auto‑plays a video when doomscrolling is detected

## Requirements

- Python 3.15+
- Webcam
- OpenCV (`opencv-python`)
- NumPy
- Optional: dlib for better posture accuracy

## Install

```bash
pip install -r requirements.txt
python scripts/download_models.py
```

Optional dlib (better posture accuracy):

```bash
pip install dlib
wget http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
bunzip2 shape_predictor_68_face_landmarks.dat.bz2
```

## Setup

1. Put your video file in the project root.
2. The default video is `skeleton banging shield.mp4` (change `self.rickroll_path` in `main.py` if you want a different one).

## Run

```bash
python main.py
```

Press `q` to quit.

## How it works

- **Posture detection** uses face landmarks (dlib) or Haar cascades (OpenCV).
- **Phone detection** uses YOLOv5 ONNX via OpenCV DNN.
- **Doomscrolling** triggers when either posture is down or a phone is detected.

## Troubleshooting

- **Phone detection not working**
  - Make sure you ran `python scripts/download_models.py`
  - Confirm `models/yolov5n.onnx` exists
- **Detection too sensitive / not sensitive enough**
  - Adjust thresholds in `main.py` (`detect_doomscroll_dlib` / `detect_doomscroll_opencv`)

## Notes

- Model files are downloaded into `models/` by the script.
- Videos and model files are ignored by `.gitignore` by default.
