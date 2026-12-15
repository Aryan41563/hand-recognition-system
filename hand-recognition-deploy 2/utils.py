"""Shared helpers: gesture list, landmark extraction and normalization."""
import numpy as np

# Edit this list to add/remove gestures. Keys 1..9 select them while collecting data.
GESTURES = ["open_palm", "fist", "thumbs_up", "peace", "pointing"]

def normalize_landmarks(hand_landmarks, handedness="Right"):
    """21 landmarks -> 63 features, invariant to position, hand size and hand side."""
    pts = np.array([[p.x, p.y, p.z] for p in hand_landmarks.landmark], dtype=np.float32)
    pts -= pts[0]                      # wrist becomes origin (translation invariance)
    scale = np.max(np.abs(pts[:, :2]))  # hand size (scale invariance)
    if scale > 0:
        pts /= scale
    if handedness == "Left":           # mirror left hand so one model fits both hands
        pts[:, 0] *= -1
    return pts.flatten()

def get_hand(results):
    """Return (landmarks, handedness label) of the first detected hand, or (None, None)."""
    if not results.multi_hand_landmarks:
        return None, None
    label = results.multi_handedness[0].classification[0].label
    return results.multi_hand_landmarks[0], label
