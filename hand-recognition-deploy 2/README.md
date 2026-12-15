---
title: Hand Recognition System
description: Hand gesture recognition using MediaPipe hand landmarks and a TensorFlow MLP classifier.
sdk: gradio
sdk_version: 4.44.1
python_version: 3.10
app_file: app.py
---

# Hand Recognition System

**Author:** Aryan Dabas (2301331530043)  
**Institution:** Noida Institute of Engineering and Technology, Greater Noida  
**Supervisor:** Dr. Ghazala Sultan

A computer-vision project that recognizes five hand gestures: `open_palm`, `fist`, `thumbs_up`, `peace`, and `pointing`.

## How it works

Webcam/image → MediaPipe Hands (21 landmarks) → landmark normalization (63 features) → trained MLP classifier → predicted gesture.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open the local Gradio URL shown in the terminal. Allow camera permission, or upload an image.

## Training and desktop demo

- `collect_data.py`: collect landmark samples using keys 1–5.
- `train.py`: train/evaluate the MLP and export Keras and TFLite models.
- `realtime.py`: original local webcam demo (uses the computer's camera and OpenCV window).

## Gestures

1. open_palm
2. fist
3. thumbs_up
4. peace
5. pointing

## Deployment on Hugging Face Spaces

1. Create a new **Public** Space at https://huggingface.co/new-space.
2. Select **Gradio** as the SDK.
3. Upload all files in this folder to the Space repository (keep `app.py`, `utils.py`, `gesture_model.keras`, `requirements.txt`, and this README at the repository root).
4. Wait for the Space to build. Open the Space URL and allow webcam access, or upload an image.

The hosted demo processes a webcam snapshot or uploaded image per submission; it is not a continuous video stream. The original `realtime.py` remains the continuous local webcam application.

## Model evaluation artefacts

`confusion_matrix.webp` and `training_curves.webp` are included as project evaluation visuals. The confusion matrix contains 769 correct predictions out of 787 evaluated examples (97.71% calculated from the displayed counts). This is a test-set result, not a guarantee of real-world performance.

## Acknowledgement

This project uses the MediaPipe and TensorFlow software libraries. Refer to their official documentation and licences when redistributing or deploying the project.
