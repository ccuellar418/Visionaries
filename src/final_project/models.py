import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pathlib import Path
import joblib

from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, cross_validate, StratifiedKFold
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score

'''
Hugging face dataset processing:
Processed 153735 images; wrote 140936 rows; skipped 12799 without hands.
'''


'''

# max number of hands to detect
MAX_NUM_HANDS = 2
# min detection/tracking confidence
MIN_CONFIDENCE = 0.5
# mediapipe task file location

MODEL_PATH = str(Path(__file__).resolve().parents[2] / "models" / "gesture_recognizer.task")

# main MediaPipe hand gesture recognition model
gesture_recognizer = vision.GestureRecognizer.create_from_options(vision.GestureRecognizerOptions(
    base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=MAX_NUM_HANDS,
    min_hand_detection_confidence=MIN_CONFIDENCE,
    min_hand_presence_confidence=MIN_CONFIDENCE,
    min_tracking_confidence=MIN_CONFIDENCE,
))
'''
if __name__ == "__main__":
    data_path = Path(__file__).resolve().parents[2] / "data" / "hagrid_data.csv"
    df = pd.read_csv(data_path)
    print(f"{len(df):,} frames")

    X = df.loc[:, "WRIST_x":"PINKY_TIP_z"]
    y = df["Gesture"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    tree_grid = GridSearchCV(DecisionTreeClassifier(), param_grid={
        "criterion": ['gini', 'entropy', 'log_loss'],
        "max_depth": [None, 2, 4, 8]
    }).fit(X_train, y_train)
    model_dir = Path(__file__).resolve().parents[2] / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    print(f"Tree accuracy: {accuracy_score(y_test, tree_grid.predict(X_test))}")
    print(f"Tree recall: {recall_score(y_test, tree_grid.predict(X_test), average="micro")}")
    print(pd.crosstab(y_test, tree_grid.predict(X_test)))
    joblib.dump(tree_grid.best_estimator_, model_dir / "gesture_tree.joblib")

    knn_grid = GridSearchCV(KNeighborsClassifier(), param_grid={
        "n_neighbors": range(2, 100),
        "weights": ["uniform", "distance"]
    }).fit(X_train, y_train)

    

    print(f"KNN accuracy: {accuracy_score(y_test, knn_grid.predict(X_test))}")
    print(f"KNN recall: {recall_score(y_test, knn_grid.predict(X_test), average="micro")}")
    print(pd.crosstab(y_test, knn_grid.predict(X_test)))
    

    
    joblib.dump(knn_grid.best_estimator_, model_dir / "gesture_knn.joblib")
