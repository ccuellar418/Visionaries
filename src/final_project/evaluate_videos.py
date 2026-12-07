# From Visionaries:
#download all eval videos from drive into directory Visionaries/eval
#from visionaries dir:
# uv run python src/final_project/evaluate_videos.py --model hagrid_tree
# uv run python src/final_project/evaluate_videos.py --run-all

import argparse
import math
from pathlib import Path
import sys

import cv2
import mediapipe as mp

import actions
import filters
from actions import run_actions
from gesture_detection import FrameGestureDetector
from handlers import handle_mediapipe_predictions
from models import create_gesture_recognizer

DEFAULT_EVAL_DIR = Path(__file__).resolve().parents[2] / "eval"
MODEL_NAMES = ("mediapipe", "hagrid_tree", "hagrid_knn", "hagrid_yolo")
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm", ".wmv", ".mpg", ".mpeg"}


def process_video(source, destination, model_name):
    cap = cv2.VideoCapture(str(source))
    writer = None
    # replace the output only after the whole video finishes
    temporary = destination.with_suffix(".partial.mp4")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise RuntimeError(f"Invalid frame rate for {source}: {fps}")
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"No readable frames in {source}")
        height, width = frame.shape[:2]
        writer = cv2.VideoWriter(
            str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )
        if not writer.isOpened():
            raise RuntimeError(f"Cannot create output video {temporary}")

        frame_gesture = FrameGestureDetector()
        actions.current_filter = filters.vignette
        frame_count = 0
        timestamp_ms = -1
        # reset tracking, gestures, and filters for each video.
        with create_gesture_recognizer(model_name) as gesture_recognizer:
            while ok:
                # same frame processing as the live video feed but using video frames instead
                frame = cv2.flip(frame, 1)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                timestamp_ms = max(timestamp_ms + 1, round(frame_count * 1000 / fps))

                prediction = gesture_recognizer.recognize_for_video(mp_image, timestamp_ms)
                gesture_result = frame_gesture.update(prediction, frame.shape)
                frame = run_actions(frame, gesture_result)
                handle_mediapipe_predictions(frame, prediction)

                writer.write(frame)
                frame_count += 1
                ok, frame = cap.read()

        writer.release()
        writer = None
        temporary.replace(destination)
        return frame_count
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if temporary.exists():
            temporary.unlink()


def main():
    parser = argparse.ArgumentParser(description="Save processed videos to eval/output-<model>.")
    model_options = parser.add_mutually_exclusive_group()
    model_options.add_argument(
        "--model", choices=MODEL_NAMES,
        default="mediapipe", help="Model (default: mediapipe)",
    )
    model_options.add_argument(
        "--run-all", action="store_true", help="Use all four models",
    )
    parser.add_argument(
        "--eval-dir", type=Path, default=DEFAULT_EVAL_DIR,
        help="Input folder (default: Visionaries/eval)",
    )
    args = parser.parse_args()
    eval_dir = args.eval_dir.resolve()
    if not eval_dir.is_dir():
        parser.error(f"Evaluation directory does not exist: {eval_dir}")
    videos = sorted(
        path for path in eval_dir.iterdir()
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not videos:
        parser.error(f"No videos found in {eval_dir}")
    if len({video.stem.lower() for video in videos}) != len(videos):
        parser.error("Rename videos with duplicate stems to avoid overwriting outputs.")
    model_names = MODEL_NAMES if args.run_all else (args.model,)
    failures = 0
    for model_name in model_names:
        output_dir = eval_dir / f"output-{model_name}"
        output_dir.mkdir(exist_ok=True)
        for source in videos:
            destination = output_dir / f"{source.stem}.mp4"
            print(f"{model_name}: {source.name}", flush=True)
            try:
                frames = process_video(source, destination, model_name)
            except Exception as exc:
                failures += 1
                print(f"  Failed: {exc}", file=sys.stderr)
            else:
                print(f"  Saved {frames} frames to {destination}", flush=True)
    total = len(videos) * len(model_names)
    print(f"Done: {total - failures} saved, {failures} failed.")
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
