from pathlib import Path

import cv2
import joblib
import pandas as pd
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
YOLO_MODEL_PATH = MODEL_DIR / "hagrid_yolo.pt"
# reformat hagrid labels to match mediapipe
# only the thumbs get renamed, every other hagrid label is chilling as is
GESTURE_NAMES = {"like": "Thumb_Up", "dislike": "Thumb_Down"}
TWO_FINGER_LABELS = {"peace", "two_up", "peace_inverted", "two_up_inverted"}
NUMERIC_LABEL_GROUPS = {
    "one": "one", "mute": "one",
    **{label: "two_up" for label in TWO_FINGER_LABELS},
    "three": "three", "three2": "three",
    "palm": "palm", "stop": "palm", "stop_inverted": "palm",
}


def _group_gesture_probabilities(classes, probabilities):
    # Combine equivalent numeric poses before choosing a winner or applying confidence.
    grouped = {}
    original = {}
    for label, probability in zip(classes, probabilities):
        label = str(label)
        original[label] = float(probability)
        group = NUMERIC_LABEL_GROUPS.get(label, label)
        grouped[group] = grouped.get(group, 0.0) + float(probability)
    label = max(grouped, key=grouped.get)
    score = grouped[label]
    # Keep the strongest three-finger variant for the detector's three2 thumb correction.
    if label == "three" and original.get("three2", 0.0) > original.get("three", 0.0):
        label = "three2"
    return label, score

#how media pipe represents gestures
"""
predictions look like this:
gestures = [[GestureCategory(category_name="Thumb_Up", score=0.95)]]
"""
class GestureCategory:
    def __init__(self, category_name, score):
        self.category_name = category_name
        self.score = score


class GesturePrediction:
    #group gestures and handlandmark data

    def __init__(self, gestures, handedness, hand_landmarks, hand_world_landmarks):
        self.gestures = gestures
        self.handedness = handedness
        self.hand_landmarks = hand_landmarks
        self.hand_world_landmarks = hand_world_landmarks


class HagridGestureRecognizer:
    #make custom hagrid model usable by existing code that already works with mediapipe

    def __init__(self, model_name="hagrid_tree", num_hands=2, hand_confidence=0.5, gesture_confidence=0.7):

        if model_name not in ("hagrid_tree", "hagrid_knn", "hagrid_yolo"):
            raise ValueError("Choose 'hagrid_tree', 'hagrid_knn', or 'hagrid_yolo'")

        self.model_name = model_name
        if model_name == "hagrid_yolo":
            from ultralytics import YOLO

            self.model = YOLO(str(YOLO_MODEL_PATH))
        else:
            self.model = joblib.load(MODEL_DIR / f"{model_name}.joblib")
        self.gesture_confidence = gesture_confidence

        # hagrid classifier only predicts gestures, not handlandmarks
        # use mediapipe's handlandmarker to get the landmarks for each hand
        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(MODEL_DIR / "hand_landmarker.task")),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=hand_confidence,
            min_hand_presence_confidence=hand_confidence,
            min_tracking_confidence=hand_confidence,
        )

        self.landmarker = vision.HandLandmarker.create_from_options(options)

    def _classify_hands_yolo(self, hands, image):
        # convert mp.Image to cv2 image
        frame = cv2.cvtColor(image.numpy_view(), cv2.COLOR_RGB2BGR)
        result = self.model.predict(frame, imgsz=384, conf=self.gesture_confidence, verbose=False)[0]

        gestures = []
        if result.boxes is not None:
            for box in result.boxes:
                cls_id = int(box.cls[0].item())
                label = str(result.names[cls_id])
                score = float(box.conf[0].item())
                category = GestureCategory(category_name=GESTURE_NAMES.get(label, label), score=score)
                gestures.append([category])

        # pad gestures w/ empty lists if the # hands is different
        while len(gestures) < len(hands):
            gestures.append([])

        return gestures

    def classify_hands(self, hands, image=None):
        #classify each hand and group results in same format as mediapipe gesture recognizer
        if self.model_name == "hagrid_yolo":
            return self._classify_hands_yolo(hands, image)

        if not hands:
            return []

        rows = []
        for hand in hands:
            coordinates = []
            for point in hand:
                coordinates.extend([point.x, point.y, point.z])
            rows.append(coordinates)
      
        features = pd.DataFrame(rows, columns=self.model.feature_names_in_)
        gestures = []
        for probabilities in self.model.predict_proba(features):
            label, score = _group_gesture_probabilities(self.model.classes_, probabilities)

            if score < self.gesture_confidence or label == "no_gesture":
                gestures.append([])
                continue
            #add gesture and score in mediapipe format
            category = GestureCategory(
                category_name=GESTURE_NAMES.get(label, label), score=score
            )
            gestures.append([category])
        return gestures

    def recognize_for_video(self, image, timestamp_ms):
        result = self.landmarker.detect_for_video(image, timestamp_ms)
        # keep handlandmarks and then add gesture information
        # this is same format that mediapipe produces
        return GesturePrediction(
            gestures=self.classify_hands(result.hand_landmarks, image),
            handedness=result.handedness,
            hand_landmarks=result.hand_landmarks,
            hand_world_landmarks=result.hand_world_landmarks,
        )

    def close(self):
        self.landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
