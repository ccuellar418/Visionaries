import math
from dataclasses import dataclass
import numpy as np
from numpy import ndarray

# MediaPipe hand landmark indices
# see: https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker
THUMB_TIP = 4
INDEX_TIP = 8
THUMB_NEAR_WEB = 2
INDEX_NEAR_WEB = 5
# pinky landmarks, base knuckle -> tip
PINKY_JOINTS = (17, 18, 19, 20)
# fingertips that should line up with the other hand's for a namaste
FINGERTIPS = (4, 8, 12, 16, 20)
# numeric hand gestures (1, 2, 3, 4, 5)
NUMERIC_GESTURES = ["one", "two_up", "peace", "three", "four", "palm"]

@dataclass
class FrameGestureResult:
    state: str = "idle"
    # rectangle as (x1, y1, x2, y2) in pixels placed on your two thumb-index webs, set once locked
    rect: tuple | None = None
    # True while a pinch is being activated
    pinch: bool = False
    # True while a thumbs up / thumbs down is being held
    thumbs_up: bool = False
    thumbs_down: bool = False
    # True while a namaste (palms pressed together) is being held
    namaste: bool = False
    # True if one, peace (two), three, four, or palm (five) is being held
    numeric: bool = False
    # numeric gesture name
    numeric_gesture_name: str = "one"
    # true while fingers are in the 'okay' gesture
    okay: bool = False
    # point to draw from while 'okay' gesture is true
    okay_draw_btwn: tuple | None = None
    canvas: ndarray | None = None

#This is used for gesture detection
class FrameGestureDetector:
    def __init__(
        self,
        touch_px=50,       # max tip-to-tip distance, in pixels, to count as touching
        pinch_px=30,       # same idea, for thumb-to-index on one hand
        lock_frames=10,     # frames the frame gesture must be held before confirming
        pinch_frames=5,    # frames a pinch must be held before confirming
        thumb_frames=8,    # frames a thumbs up/down must be held before confirming
        align_px=70,       # max distance, in pixels, between matching fingertips on the two hands
        smoothing=0.5,     # mess w this one# 0 = no smoothing, closer to 1 = smoother but laggier
        numeric_frames=60, # frames a numeric gesture must be present before changing filter
        okay_frames=15
    ):
        self.touch_px = touch_px
        self.pinch_px = pinch_px
        self.lock_frames = lock_frames
        self.pinch_frames = pinch_frames
        self.thumb_frames = thumb_frames
        self.align_px = align_px
        self.smoothing = smoothing
        self.numeric_frames = numeric_frames
        self.okay_frames = okay_frames
        self.thumbs_up_count = 0
        self.thumbs_down_count = 0
        self.namaste_count = 0
        self.numeric_count = 0
        self.okay_count = 0
        self.okay_point = None
        self.okay_prev = None
        self.last_numeric_gesture = ""
        self.canvas = None

        self.idle_state()

    def idle_state(self):
        """Drop the rectangle and go back to waiting for the frame gesture."""
        self.locked = False
        self.frozen = False
        self.hold_count = 0
        self.pinch_count = 0
        self.rect = None
        self.canvas = None

    def confirm_rectangle(self, prediction, frame_shape):
        """
        Frame gesture detection only. Returns True once both thumb-to-index connections
        have been held for lock_frames consecutive frames.
        """
        hands = _hands_in_pixels(prediction, frame_shape)
        if len(hands) < 2: #need 2 hands to make arectangle
            self.hold_count = 0
            return False

        a, b = hands[0], hands[1]

        # are these two within touching distance? boolean style
        touch1 = math.dist(a[THUMB_TIP], b[INDEX_TIP]) < self.touch_px
        touch2 = math.dist(b[THUMB_TIP], a[INDEX_TIP]) < self.touch_px

        if touch1 and touch2: 
            self.hold_count += 1
        else:
            self.hold_count = 0
        return self.hold_count >= self.lock_frames

    def confirm_pinch(self, prediction, frame_shape):
        """
        Pinch detection only. Returns True once any visible hand has held its own
        thumb tip on its own index tip for pinch_frames consecutive frames.
        Works with just one hand in view.
        """
        pinching = False
        for hand in _hands_in_pixels(prediction, frame_shape):
            if math.dist(hand[THUMB_TIP], hand[INDEX_TIP]) < self.pinch_px:
                pinching = True
                break  # one pinching hand is good to switch the boolean
        if pinching:
            self.pinch_count += 1
        else:
            self.pinch_count = 0
        return self.pinch_count >= self.pinch_frames

    def confirm_thumbs_up(self, prediction):
        """
        Thumbs up detection only. Returns True once any visible hand has been
        recognized as "Thumb_Up" by the gesture model for thumb_frames consecutive frames.
        """
        if _has_gesture(prediction, "Thumb_Up"):
            self.thumbs_up_count += 1
        else:
            self.thumbs_up_count = 0
        return self.thumbs_up_count >= self.thumb_frames

    def confirm_thumbs_down(self, prediction):
        """
        Thumbs down detection only. Returns True once any visible hand has been
        recognized as "Thumb_Down" by the gesture model for thumb_frames consecutive frames.
        """
        if _has_gesture(prediction, "Thumb_Down"):
            self.thumbs_down_count += 1
        else:
            self.thumbs_down_count = 0
        return self.thumbs_down_count >= self.thumb_frames

    def is_namaste_pose(self, prediction, frame_shape):
        
        # True if this frame looks like namaste (like a clap)
        hands = _hands_in_pixels(prediction, frame_shape)
        if len(hands) < 2:
            return False
        a, b = hands[0], hands[1]

        # palms together mirror each other=
        pinkies_touch = all(math.dist(a[i], b[i]) < self.touch_px for i in PINKY_JOINTS)
        fingers_line_up = all(math.dist(a[i], b[i]) < self.align_px for i in FINGERTIPS)
        return pinkies_touch and fingers_line_up

    def confirm_namaste(self, namaste_pose):
        # makes sure the namaste is held for the min frames
        if namaste_pose:
            self.namaste_count += 1
        else:
            self.namaste_count = 0
        return self.namaste_count >= self.lock_frames

    def is_numeric(self, prediction):
        # returns True if a numeric gesture was 
        return any(_has_gesture(prediction, gesture) for gesture in NUMERIC_GESTURES)

    def get_numeric_gesture(self, prediction):
        # returns the name of the current gesture (if numeric)
        for gesture in NUMERIC_GESTURES:
            if _has_gesture(prediction, gesture):
                return gesture

    def confirm_numeric(self, numeric_pose):
        if numeric_pose:
            self.numeric_count += 1
        else:
            self.numeric_count = 0
        return self.numeric_count >= self.numeric_frames

    def confirm_okay(self, prediction, frame_shape):
        # confirms an 'ok' gesture has been held for okay_frames num frames, and identifies point to draw from
        # for 'okay' drawing action, make canvas to store state of line
        if self.canvas is None: # or self.canvas.shape != frame_shape ? 
            self.canvas = np.zeros(frame_shape) # maybe add dtype=np.uint8

        if _has_gesture(prediction, "ok"):
            self.okay_count += 1
            # get hand landmarks
            for hand in _hands_in_pixels(prediction, frame_shape):
                #if math.dist(hand[THUMB_TIP], hand[INDEX_TIP]) < self.pinch_px:
                    curr_point = _midpoint(hand[THUMB_TIP], hand[INDEX_TIP])
                    curr_point = [round(pt) for pt in curr_point]

                    if self.okay_point is None:
                        self.okay_point = curr_point
                    # if there is a stored okay point but no prev point, set the stored okay point to prev and store the new curr point
                    elif self.okay_point is not None:
                        self.okay_prev = self.okay_point
                        self.okay_point = curr_point
                    
        else:
            self.okay_count = 0
            self.okay_point, self.okay_prev = None

        return self.okay_count >= self.okay_frames, [self.okay_prev, self.okay_point]

    def update(self, prediction, frame_shape):
        """Call once per frame with the MediaPipe result. Returns a FrameGestureResult."""
        pinch = False
        thumbs_up = self.confirm_thumbs_up(prediction)
        thumbs_down = self.confirm_thumbs_down(prediction)
        namaste_pose = self.is_namaste_pose(prediction, frame_shape)
        namaste = self.confirm_namaste(namaste_pose)
        numeric = self.is_numeric(prediction)
        okay, okay_draw_btwn = self.confirm_okay(prediction, frame_shape)

        numeric_gesture_name = ""

        if namaste_pose:
            # hands pressed together 
            self.hold_count = 0
        elif not self.locked:
            self.locked = self.confirm_rectangle(prediction, frame_shape)
        elif not self.frozen:
            pinch = self.confirm_pinch(prediction, frame_shape)
            if pinch:
                self.frozen = True

        # if gesture is numeric
        if numeric:
            # get the gesture's name
            gesture = self.get_numeric_gesture(prediction)
            # if it's the same as the last numeric gesture
            if gesture == self.last_numeric_gesture:
               # and this gesture has been held for the minimum number of frames
               if self.confirm_numeric(numeric):
                    # set the gesture's name
                    numeric_gesture_name = self.get_numeric_gesture(prediction)
            # otherwise, update last numeric gesture
            else:
                self.last_numeric_gesture = gesture

        # once locked, follow the anchors whenever both hands are visible;
        # if a hand drops out, keep the last rectangle
        hands = _hands_in_pixels(prediction, frame_shape)
        if self.locked and len(hands) >= 2 and not self.frozen and self.pinch_count == 0:
            self._update_rect(hands[0],hands[1])

        if self.frozen:
            state="frozen"
        elif self.locked:
            state = "locked"
        elif self.hold_count > 0:
            state = "locking"
        else: 
            state = "idle"

        if self.locked and self.rect:
            x1, y1, x2, y2 = self.rect
            rect = (round(x1), round(y1), round(x2), round(y2))
        else:
            rect = None
        
        return FrameGestureResult(state, rect, pinch, thumbs_up, thumbs_down, namaste, numeric, numeric_gesture_name, okay, okay_draw_btwn, self.canvas)

    def _update_rect(self, a, b):
        web_a = _midpoint(a[THUMB_NEAR_WEB], a[INDEX_NEAR_WEB])
        web_b = _midpoint(b[THUMB_NEAR_WEB], b[INDEX_NEAR_WEB])

        # web_{a|b}[0] = horizontal coordinate
        # web_{a|b}[1] = vertical coordinate
        left = min(web_a[0], web_b[0])
        right = max(web_a[0], web_b[0])
        top = min(web_a[1], web_b[1])
        bottom = max(web_a[1], web_b[1])

        if self.rect is None or self.smoothing <= 0:
            self.rect = (left, top, right, bottom)
            return
        
        s = self.smoothing
        old_left, old_top, old_right, old_bottom = self.rect
        self.rect = (
            s * old_left + (1 - s) * left,
            s * old_top + (1 - s) * top,
            s * old_right + (1 - s) * right,
            s * old_bottom + (1 - s) * bottom,
        )

def _hands_in_pixels(prediction, frame_shape):
    """Return every detected hand as a list of (x, y) pixel points."""
    h, w = frame_shape[:2]
    hands = []
    for hand in prediction.hand_landmarks:
        # give the hands their landmark points
        points = [(landmark.x * w, landmark.y * h) for landmark in hand]
        hands.append(points)
    return hands  

def _has_gesture(prediction, name):
    """True if any visible hand's top gesture from the model is `name` (e.g. "Thumb_Up")."""
    for gestures in prediction.gestures:
        if gestures and gestures[0].category_name == name:
            return True
    return False

def _midpoint(p, q):
    return ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)