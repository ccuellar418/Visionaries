import argparse
import cv2
import mediapipe as mp
import sys
import time

from actions import run_actions
from gesture_detection import FrameGestureDetector
from handlers import handle_mediapipe_predictions
from models import create_gesture_recognizer

def main():
    parser = argparse.ArgumentParser(description="use selected model for gesture recognition")
    parser.add_argument(
        "--model", choices=("mediapipe", "hagrid_tree", "hagrid_knn", "hagrid_yolo"),
        default="mediapipe", help="Gesture model to use (default: mediapipe)",
    )
    args = parser.parse_args()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print(f"Error opening camera, exiting...")
        sys.exit(1)

    frame_gesture = FrameGestureDetector()
    start = time.monotonic()

    try:
        with create_gesture_recognizer(args.model) as gesture_recognizer:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                # create mediapipe image from mirrored view
                # note: must convert from BGR to RGB first, since opencv returns BGR images
                frame = cv2.flip(frame, 1)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

                # video mode needs a steadily increasing timestamp in ms.
                # see: https://developers.google.com/edge/api/mediapipe/js/tasks-vision.gesturerecognizer#gesturerecognizerrecognizeforvideo_gesturerecognizerrecognizeforvideo
                timestamp_ms = int((time.monotonic() - start) * 1000)

                """
                predictions look like this:
                gestures = [[Category(category_name="Thumb_Up", score=0.95)]]
                handedness = [[Category(category_name="Right", score=0.99)]]
                hand_landmarks = [[NormalizedLandmark(x=0.5, y=0.6, z=0.0), + 20 more]]
                hand_world_landmarks = [[Landmark(x=0.02, y=0.04, z=-0.01), + 20 more]]
                """
                # on the frame, run the gesture-recognizer model specified by the command-line --model argument to identify the gesture present
                # for mediapipe (default) model, see: https://developers.google.com/edge/mediapipe/solutions/vision/gesture_recognizer#task_output
                prediction = gesture_recognizer.recognize_for_video(mp_image, timestamp_ms)

                # todo/idea -- consider adding a step here to call a function or reference a new file
                #  that recognizes extra gestures not built-in to mediapipe so that gesture_detection is more cohesive ?

                # detect every gesture: the two-handed rectangle, namaste, pinch (to lock), thumbs up+down, numbers, and okay
                gesture_result = frame_gesture.update(prediction, frame.shape)

                # run the actions for whatever gestures were detected (filter, rectangle, labels, thumbs, drawing)
                frame = run_actions(frame, gesture_result)

                # draw hand & labels on each frame w/ the predicted results
                handle_mediapipe_predictions(frame, prediction)
                cv2.imshow(f"Gesture Recognition ({args.model})", frame)

                # press q to quit
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break

    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
