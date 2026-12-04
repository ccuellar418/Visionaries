from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pathlib import Path


# max number of hands to detect
MAX_NUM_HANDS = 2
# min detection/tracking confidence
MIN_CONFIDENCE = 0.35
# mediapipe task file location
MODEL_PATH = str(Path(__file__).resolve().parents[2] / "models" / "gesture_recognizer.task")

def create_gesture_recognizer(model_name="mediapipe"):
    if model_name in ("hagrid_tree", "hagrid_knn", "hagrid_yolo"):
        from hagrid_recognizer import HagridGestureRecognizer
        gesture_confidence = 0.5 if model_name == "hagrid_yolo" else 0.7
        return HagridGestureRecognizer(
            model_name,
            num_hands=MAX_NUM_HANDS,
            hand_confidence=MIN_CONFIDENCE,
            gesture_confidence=gesture_confidence,
        )
    #default to mediapipe
    else:
        options = vision.GestureRecognizerOptions(
            base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=MAX_NUM_HANDS,
            min_hand_detection_confidence=MIN_CONFIDENCE,
            min_hand_presence_confidence=MIN_CONFIDENCE,
            min_tracking_confidence=MIN_CONFIDENCE,
        )
        return vision.GestureRecognizer.create_from_options(options)
