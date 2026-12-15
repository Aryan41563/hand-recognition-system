"""Real-time gesture recognition with smoothing and FPS counter. Press q to quit."""
import time, cv2, numpy as np
from collections import deque, Counter
import mediapipe as mp
import tensorflow as tf
from utils import GESTURES, normalize_landmarks, get_hand

model = tf.keras.models.load_model("gesture_model.keras")
mp_hands, mp_draw = mp.solutions.hands, mp.solutions.drawing_utils
history = deque(maxlen=7)   # majority vote over last 7 frames removes flicker
CONF_THRESHOLD = 0.7

def on_gesture(name):
    """Hook: map gestures to actions here (e.g. pyautogui key presses, volume control)."""
    pass

cap = cv2.VideoCapture(0)
prev = time.time()
with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.6) as hands:
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        lm, side = get_hand(res)
        label = "No hand"
        if lm:
            mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)
            probs = model.predict(normalize_landmarks(lm, side)[None], verbose=0)[0]
            history.append(int(probs.argmax()) if probs.max() >= CONF_THRESHOLD else -1)
            vote = Counter(history).most_common(1)[0][0]
            if vote != -1:
                label = f"{GESTURES[vote]} ({probs[vote]:.0%})"
                on_gesture(GESTURES[vote])
            else:
                label = "Unsure"
        else:
            history.clear()
        now = time.time(); fps = 1 / (now - prev); prev = now
        cv2.putText(frame, label, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f"FPS: {fps:.0f}", (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 0), 2)
        cv2.imshow("Hand Gesture Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
cap.release(); cv2.destroyAllWindows()
