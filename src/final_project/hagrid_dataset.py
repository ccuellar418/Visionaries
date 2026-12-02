"""Convert HaGRID images to hand landmarks with their original class labels."""

import argparse
import csv
from itertools import islice
from pathlib import Path
import mediapipe as mp
import numpy as np
from datasets import load_dataset
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


PROJECT_PATH = Path(__file__).resolve().parents[2]
# mediapipe hand landmarker model
LANDMARK_MODEL_PATH = PROJECT_PATH / "models" / "hand_landmarker.task"
# output path
DATASET_PATH = PROJECT_PATH / "data" / "hagrid_data.csv"
#dataset from huggingface
DATASET_NAME = "cj-mills/hagrid-classification-512p-no-gesture-150k"

#media pipe hand landmarks
LANDMARKS = (
    "WRIST,THUMB_CMC,THUMB_MCP,THUMB_IP,THUMB_TIP,"
    "INDEX_FINGER_MCP,INDEX_FINGER_PIP,INDEX_FINGER_DIP,INDEX_FINGER_TIP,"
    "MIDDLE_FINGER_MCP,MIDDLE_FINGER_PIP,MIDDLE_FINGER_DIP,MIDDLE_FINGER_TIP,"
    "RING_FINGER_MCP,RING_FINGER_PIP,RING_FINGER_DIP,RING_FINGER_TIP,"
    "PINKY_MCP,PINKY_PIP,PINKY_DIP,PINKY_TIP"
).split(",")


def process_hugging_face(output_path=DATASET_PATH, limit=None):
    if limit is not None and limit <= 0:
        raise ValueError("limit must be greater than zero")

    if not LANDMARK_MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Hand Landmarker model not found: {LANDMARK_MODEL_PATH}. "
        )

    # "train" is from hf dataset, its the only collection in dataset
    ds = load_dataset(DATASET_NAME, split="train", streaming=True)
    label_feature = ds.features["label"]
    gesture_images = ds if limit is None else islice(ds, limit)

    # settings for handlandmarker
    # treat each photo independetly, only one hand per image
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(LANDMARK_MODEL_PATH)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    processed = 0
    written = 0
    skipped = 0

    #load landmark detector (from mediapipe handlandmarker task model)
    landmarker = vision.HandLandmarker.create_from_options(options)
    output = output_path.open("w", newline="", encoding="utf-8")
    writer = csv.writer(output)
    #column names are landmark_x, landmark_y, landmark_z for each
    writer.writerow(
        [f"{name}_{axis}" for name in LANDMARKS for axis in "xyz"]
        + ["Gesture"]
    )

    for gesture in gesture_images:
        frame = np.array(gesture["image"].convert("RGB"))
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        prediction = landmarker.detect(image)
        processed += 1
        #if no hand detected, skip
        if not prediction.hand_landmarks:
            skipped += 1
        
        else:
            #write coords to dataset
            landmarks = prediction.hand_landmarks[0]
            gesture_name = label_feature.int2str(gesture["label"])
            writer.writerow(
                [value for point in landmarks for value in (point.x, point.y, point.z)]
                + [gesture_name]
            )
            written += 1
        #report progress every 100 images
        if processed % 100 == 0:
            print(f"Processed {processed} images; wrote {written} rows", end="\r")
    output.close()
    landmarker.close()

    print(f"Processed {processed} images; wrote {written} rows; skipped {skipped} without hands.")
    print(f"Saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=DATASET_PATH,
        help="CSV destination (default: data/hagrid_data.csv)",
    )
    parser.add_argument("--limit", type=int, help="Maximum number of images to process")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be greater than zero")
    process_hugging_face(args.output, args.limit)


if __name__ == "__main__":
    main()
