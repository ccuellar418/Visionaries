from pathlib import Path

import joblib
import pandas as pd
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
# reformat hagrid labels to match mediapipe
GESTURE_NAMES = {"like": "Thumb_Up", "dislike": "Thumb_Down"} # TODO?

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

    def __init__(self, model_name="hagrid_tree", 
                 num_hands=2, hand_confidence=0.5, gesture_confidence=0.7):
        
        if model_name not in ("hagrid_tree", "hagrid_knn"):
            raise ValueError("Choose 'hagrid_tree' or 'hagrid_knn'")

        self.model = joblib.load(MODEL_DIR / f"{model_name}.joblib")
        self.gesture_confidence = gesture_confidence

        # hagrid classifier only predicts gestures, not handlandmarks
        # use mediapipe's handlandmarker to get the landmarks for each hand
        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(
                model_asset_path=str(MODEL_DIR / "hand_landmarker.task")
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=hand_confidence,
            min_hand_presence_confidence=hand_confidence,
            min_tracking_confidence=hand_confidence,
        )

        self.landmarker = vision.HandLandmarker.create_from_options(options)

    def classify_hands(self, hands):
        #classify each hand and group results in same format as mediapipe gesture recognizer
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
            best = probabilities.argmax()
            label = str(self.model.classes_[best])
            score = float(probabilities[best])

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
            gestures=self.classify_hands(result.hand_landmarks),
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
