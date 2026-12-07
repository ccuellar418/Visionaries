import cv2
import filters
import numpy as np

from editing import apply_filter, polygon_mask, rectangle_mask, okay_draw_line, overlay_canvas

# default filter to use
current_filter = filters.vignette

def run_actions(frame, gesture_result):
    global current_filter

    # Run every action for the gestures detected this frame, in draw order.
    # Call once per frame with the FrameGestureResult from FrameGestureDetector.update().
    # Returns the edited frame.

    frame = filter_rectangle(frame, gesture_result)
    draw_rectangle(frame, gesture_result)
    draw_state_label(frame, gesture_result)

    # change filter depending on finger
    # Disable filter changes when drawing. it was happening and it shouldnt
    if gesture_result.numeric and gesture_result.state == "frozen" and not gesture_result.okay:
        gesture = gesture_result.numeric_gesture_name
        # see NUMERIC_GESTURES in gesture_detection.py for what each label looks like
        if gesture in ["one", "mute"]:
            current_filter = filters.vignette
        elif gesture in ["two_up", "peace"]:
            current_filter = filters.thermal
        elif gesture in ["three", "three2"]:
            current_filter = filters.chrome
        elif gesture == "four":
            current_filter = filters.pixelate
        elif gesture in ["palm", "stop"]:
            current_filter = filters.inferno

    # thumbs up's action (stopping the filter) happens in FrameGestureDetector,
    # since it owns the rectangle; once it's dropped, nothing above draws.
    # run the thumbs down action while the gesture is held
    if gesture_result.thumbs_down:
        frame = thumbs_down_action(frame, gesture_result)


    # runs if 'ok' has been held for 15 frames
    if gesture_result.okay:
        okay_action(frame, gesture_result)
    if gesture_result.canvas is not None:
        frame = overlay_canvas(frame, gesture_result.canvas)
    
    return frame


def filter_rectangle(frame, gesture_result):
    # Apply the filter inside the rectangle once it's locked.
    if gesture_result.rect is None:
        return frame
    # namaste box is slanted, so mask the 4 corners instead of the rectangle
    if gesture_result.quad:
        mask = polygon_mask(frame, gesture_result.quad)
    else:
        mask = rectangle_mask(frame, *gesture_result.rect)
    return apply_filter(frame, mask, current_filter)


def draw_rectangle(frame, gesture_result):
    # Draw the rectangle outline once it's locked.
    if gesture_result.rect is None:
        return frame
    if gesture_result.quad:
        cv2.polylines(frame, [np.array(gesture_result.quad, dtype=np.int32)], True, (0, 255, 0), 5)
        return frame
    x1, y1, x2, y2 = gesture_result.rect
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 5)
    return frame


def draw_state_label(frame, gesture_result):
    # Show the current gesture state in the top left corner.
    if gesture_result.pinch:
        state_label = "freeze"
    else:
        state_label = gesture_result.state
    cv2.putText(frame, state_label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    return frame


#TODO: make thse acutally an aciton
# proposed action: clear screen/erase drawings
def thumbs_down_action(frame, gesture_result):
    # idea (u dont have to do this i just thought of it) -- have anything that draws on the screen set a global 
        # var that u can check to see if there's anything drawn on the screen that can be erased
    cv2.putText(frame, "THUMBS DOWN", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    gesture_result.canvas.fill(0)
    return frame


#TODO: make this actually an action
def namaste_action(frame):
    cv2.putText(frame, "NAMASTE", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 255), 2)
    return frame

def okay_action(frame, gesture_result):
    start = gesture_result.okay_draw_btwn[0]
    end = gesture_result.okay_draw_btwn[1]

    cv2.putText(frame, "DRAWING MODE ACTIVE", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 255), 2)
    cv2.putText(frame, str(start), (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 255), 2)
    cv2.putText(frame, str(end), (10, 190), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 255), 2)

    #fixes edge case where it would detect with no coords. that is an error
    if start is None or end is None:
        return

    # add line to canvas
    gesture_result.canvas = okay_draw_line(frame, gesture_result.canvas, start, end)
