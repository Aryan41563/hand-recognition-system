"""Collect training samples. Hold keys 1-9 to record that gesture; press q to quit."""
import os, csv, cv2
import mediapipe as mp
from utils import GESTURES, normalize_landmarks, get_hand

os.makedirs("data", exist_ok=True)
path = "data/landmarks.csv"
new_file = not os.path.exists(path)
f = open(path, "a", newline="")
writer = csv.writer(f)
if new_file:
    writer.writerow(["label"] + [f"f{i}" for i in range(63)])

mp_hands, mp_draw = mp.solutions.hands, mp.solutions.drawing_utils
counts = {g: 0 for g in GESTURES}
cap = cv2.VideoCapture(0)
with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7) as hands:
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        lm, side = get_hand(res)
        key = cv2.waitKey(1) & 0xFF
        if lm:
            mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)
            if ord("1") <= key <= ord(str(min(9, len(GESTURES)))):
                idx = key - ord("1")
                writer.writerow([idx] + normalize_landmarks(lm, side).tolist())
                counts[GESTURES[idx]] += 1
        y = 25
        for i, g in enumerate(GESTURES):
            cv2.putText(frame, f"[{i+1}] {g}: {counts[g]}", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            y += 25
        cv2.imshow("Collect data (hold 1-9, q to quit)", frame)
        if key == ord("q"):
            break
f.close(); cap.release(); cv2.destroyAllWindows()
