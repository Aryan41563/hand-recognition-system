"""Gradio web demo for the Hand Gesture Recognition project."""
import gradio as gr
import mediapipe as mp
import numpy as np
import tensorflow as tf
from utils import GESTURES, normalize_landmarks

MODEL_PATH = "gesture_model.keras"
CONFIDENCE_THRESHOLD = 0.70
model = tf.keras.models.load_model(MODEL_PATH)
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


def recognize(image):
    if image is None:
        return None, "Please enable your camera or upload an image."

    # Gradio supplies an RGB numpy image.
    rgb = np.asarray(image, dtype=np.uint8).copy()
    result_text = "No hand detected"

    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.7,
    ) as hands:
        result = hands.process(rgb)
        if result.multi_hand_landmarks:
            landmarks = result.multi_hand_landmarks[0]
            handedness = result.multi_handedness[0].classification[0].label
            features = normalize_landmarks(landmarks, handedness)[None, :]
            probabilities = model.predict(features, verbose=0)[0]
            index = int(np.argmax(probabilities))
            confidence = float(probabilities[index])

            mp_draw.draw_landmarks(rgb, landmarks, mp_hands.HAND_CONNECTIONS)
            if confidence >= CONFIDENCE_THRESHOLD:
                result_text = f"Gesture: {GESTURES[index]} | Confidence: {confidence:.1%}"
            else:
                result_text = f"Uncertain prediction | Highest confidence: {confidence:.1%}"

    return rgb, result_text


demo = gr.Interface(
    fn=recognize,
    inputs=gr.Image(sources=["webcam", "upload"], type="numpy", label="Webcam or hand image"),
    outputs=[
        gr.Image(type="numpy", label="Hand landmarks"),
        gr.Textbox(label="Recognition result"),
    ],
    title="Hand Recognition System",
    description=(
        "Recognizes five hand gestures: open_palm, fist, thumbs_up, peace and pointing. "
        "Allow camera access or upload a hand image. This demo predicts one image at a time."
    ),
    examples=None,
)

if __name__ == "__main__":
    demo.launch()
