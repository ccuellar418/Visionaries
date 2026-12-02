# Visionaries

Computer Vision Project that we believe is really cool!

## Getting started

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and open a terminal in `Visionaries`.
2. Run `uv sync` to install dependencies.
3. Go to [MediaPipe Gesture Recognizer page](https://ai.google.dev/edge/mediapipe/solutions/vision/gesture_recognizer) and download the Gesture Recognizer model from its Models section. Create a folder named `models` inside `Visionaries` (alongside `src`), then move the downloaded `gesture_recognizer.task` file into it. The final location should be `Visionaries/models/gesture_recognizer.task`

4. Start the final project:

   ```sh
   cd src/final_project
   uv run python main.py
   ```

# Custom Model Selection

Custom gesture recognizer model trained from this dataset: https://huggingface.co/datasets/cj-mills/hagrid-classification-512p-no-gesture-150k 

The dataset was processed into hand landmark coordinates using Media Pipes hand landmarker model. That data was then used to train a decision tree model and a KNN model.

1. Download the hagrid_tree.joblib and hagrid_knn.joblib from google drive folder and add to models directory
2. Run main.py and use --model arg to select a model (mediapipe, hagrid_tree, hagrid_knn)
   ```sh
   cd src/final_project
   uv run python main.py --model hagrid_tree
   ```