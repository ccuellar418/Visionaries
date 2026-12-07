import math
from dataclasses import dataclass
import numpy as np
from numpy import ndarray

# MediaPipe hand landmark indices
# see: https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker
WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
INDEX_MIDDLE_JOINT = 6
THUMB_NEAR_WEB = 2
INDEX_NEAR_WEB = 5
MIDDLE_TIP = 12
# pinky landmarks, base knuckle -> tip
PINKY_JOINTS = (17, 18, 19, 20)
# points (other than the pinky) that should line up with the other hand's for a namaste
NAMASTE_ALIGN_POINTS = (WRIST, 4, 8, 12, 16)
# once a namaste is on, its thresholds loosen by this much so it doesn't flicker off
NAMASTE_RELEASE_SCALE = 1.4
# numeric hand gestures (1, 2, 3, 4, 5) paired with the associated hagrid labels
# hagrid has a couple of labels for the same number of finger up
NUMERIC_GESTURES = {
    "one": 1,
    "mute": 1,
    "two_up": 2,
    "peace": 2,
    "three": 3,
    "three2": 3,
    "four": 4,
    "palm": 5,
    "stop": 5,
}
# how far (in palm widths) the tip of the thumb has to be from the pinky knuckle to count as "sticking out"
THUMB_OUT_SCALE = 1.3
# palm width has to be at least this much of the wrist-to-index-knuckle length to count as facing the cam
PALM_FACING_SCALE = 0.4

@dataclass
class FrameGestureResult:
    state: str = "idle"
    # rectangle as (x1, y1, x2, y2) in pixels placed on your two thumb-index webs, set once locked
    rect: tuple | None = None
    # namaste box as 4 (x, y) corners, slanted to match the hands, None for the rectangle gesture
    quad: tuple | None = None
    # True while a pinch is being activated
    pinch: bool = False
    # True while a thumbs up / thumbs down is being held
    thumbs_up: bool = False
    thumbs_down: bool = False
    # True while a namaste (palms pressed together) is being held
    namaste: bool = False
    # True if a 1-5 finger gesture (this is the NUMERIC_GESTURES) is present
    numeric: bool = False
    # finger count (1-5) for filter changing
    number: int = 0
    # True while drawing: the okay sign has been held for 3 frames
    # and there's an actual real point to draw at
    okay: bool = False
    # (previous point, current point) is the tuple and the line gets drawn between them
    okay_draw_btwn: tuple | None = None
    # the drawing as the same size as the frame. lines get added while drawing and stay until a thumbs down
    canvas: ndarray | None = None

#This is used for gesture detection
class FrameGestureDetector:
    def __init__(
        self,
        touch_px=50,       # max tip-to-tip distance, in pixels, to count as touching
        pinch_px=25,       # same idea, for thumb-to-index on one hand
        lock_frames=10,     # frames the frame gesture must be held before confirming
        pinch_frames=5,    # frames a pinch must be held before confirming
        thumb_frames=8,    # frames a thumbs up/down must be held before confirming
        align_px=70,       # max avg distance, in pixels, between the other matching namaste points
        release_frames=3,  # bad frames in a row before a held namaste turns off
        smoothing=0.5,     # mess w this one# 0 = no smoothing, closer to 1 = smoother but laggier
        numeric_frames=7,  # frames a numeric gesture must be present before changing filter
        numeric_vote_frames=5, # need the 5 frames for it to lock on the number you are holding up
        okay_frames=3,     # num of frames an okay sign must be held before drawing starts
        okay_px=60         # max thumb-to-index tip distance for the okay sign to have a point to draw from
    ):
        self.touch_px = touch_px
        self.pinch_px = pinch_px
        self.lock_frames = lock_frames
        self.pinch_frames = pinch_frames
        self.thumb_frames = thumb_frames
        self.align_px = align_px
        self.release_frames = release_frames
        self.smoothing = smoothing
        self.numeric_frames = numeric_frames
        self.okay_frames = okay_frames
        self.thumbs_up_count = 0
        self.thumbs_down_count = 0
        self.namaste_count = 0
        self.namaste_active = False
        self.numeric_count = 0
        self.okay_count = 0
        self.okay_point = None
        self.okay_prev = None
        self.okay_blocked = False
        self.numeric_vote_frames = numeric_vote_frames
        self.numeric_votes = []
        self.last_numeric = None
        self.canvas = None
        self.okay_px = okay_px

        self.idle_state()

    def idle_state(self):
        """Drop the rectangle and go back to waiting for the frame gesture."""
        self.locked = False
        self.frozen = False
        self.hold_count = 0
        self.pinch_count = 0
        self.thumbs_up_count = 0
        self.mode = None  # which gesture made the box, "rectangle" or "namaste", None when there's no box
        self.rect = None
        self.quad = None

    def confirm_rectangle(self, prediction, frame_shape):
        """
        Frame gesture detection only. Returns True once both thumb-to-index connections
        have been held for lock_frames consecutive frames.
        """
        hands = _hands_in_pixels(prediction, frame_shape)
        if len(hands) < 2: # need 2 hands to make a rectangle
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

    def confirm_thumbs_up(self, prediction, hands):
        """
        Thumbs up detection only. Returns True once any visible hand has been
        recognized as "Thumb_Up" by the gesture model for thumb_frames consecutive frames.
        """
        if _has_thumb_gesture(prediction, hands, "Thumb_Up"):
            self.thumbs_up_count += 1
        else:
            self.thumbs_up_count = 0
        return self.thumbs_up_count >= self.thumb_frames

    def confirm_thumbs_down(self, prediction, hands):
        """
        Thumbs down detection only. Returns True once any visible hand has been
        recognized as "Thumb_Down" by the gesture model for thumb_frames consecutive frames.
        """
        if _has_thumb_gesture(prediction, hands, "Thumb_Down"):
            self.thumbs_down_count += 1
        else:
            self.thumbs_down_count = 0
        return self.thumbs_down_count >= self.thumb_frames

    def is_namaste_pose(self, hands):
        # True if this frame looks like namaste (like a clap)
        if len(hands) < 2:
            return False
        a, b = hands[0], hands[1]

        # palms together mirror each other, so landmark i on one hand
        # should sit on landmark i of the other hand
        pinky_gap = _mean_gap(a, b, PINKY_JOINTS)
        align_gap = _mean_gap(a, b, NAMASTE_ALIGN_POINTS)

        scale = NAMASTE_RELEASE_SCALE if self.namaste_active else 1.0
        return pinky_gap < self.touch_px * scale and align_gap < self.align_px * scale

    def confirm_namaste(self, namaste_pose):
        # makes sure the namaste is held for the min amount of frames,
        # but does not reset if there is a bad frame, instead just deducts
        # a count off of it
        if namaste_pose:
            self.namaste_count = min(self.namaste_count + 1, self.lock_frames)
        else:
            self.namaste_count = max(self.namaste_count - 1, 0)

        if self.namaste_count >= self.lock_frames:
            self.namaste_active = True
        elif self.namaste_count <= self.lock_frames - self.release_frames:
            self.namaste_active = False
        return self.namaste_active

    def is_numeric(self, prediction):
        # returns True if any hand is holding up a numeric gesture this frame
        return any(_has_gesture(prediction, gesture) for gesture in NUMERIC_GESTURES)

    def get_number(self, prediction, hands):
        # returns the number (1-5) the first numeric hand is holding up, None if there isn't one
        for gestures, hand in zip(prediction.gestures, hands):
            if gestures and gestures[0].category_name in NUMERIC_GESTURES:
                label = gestures[0].category_name
                number = NUMERIC_GESTURES[label]
                if not _palm_facing(hand):
                    return number
                if number == 5 and _thumb_tucked(hand):
                    return 4 #this is because it keeps thinking its stop but its not
                if number == 2 and _thumb_out(hand):
                    return 3 # it keeps registering thumb finger middle as peace, when its not
                if label == "three2" and _thumb_tucked(hand):
                    return 2 # same as above but vise versa
                return number
        return None

    def vote_numeric(self, prediction, hands):
        self.numeric_votes.append(self.get_number(prediction, hands))
        # only keep the last numeric_vote_frames votes, drop the oldest one off the front
        if len(self.numeric_votes) > self.numeric_vote_frames:
            self.numeric_votes.pop(0)

        # count how many times each number got voted for
        counts = {}
        for vote in self.numeric_votes:
            counts[vote] = counts.get(vote, 0) + 1

        # no number in most of the frames means your hand isn't holding one up
        if counts.get(None, 0) > len(self.numeric_votes) // 2:
            return None
        counts.pop(None, None)
        # otherwise the number with the most votes wins, it doesn't need more than half
        return max(counts, key=counts.get)

    def confirm_numeric(self, number):
        # the same number has to win the vote for num of frames before it changes the filter.
        # resets whenever a different number wins, a frame with no number just takes 1 off the count
        if number is None:
            self.numeric_count = max(self.numeric_count - 1, 0)
        elif number == self.last_numeric:
            self.numeric_count = min(self.numeric_count + 1, self.numeric_frames)
        else:
            self.numeric_count = 0
            self.last_numeric = number
        return self.numeric_count >= self.numeric_frames

    def confirm_okay(self, prediction, frame_shape):
        '''confirms an 'ok' gesture has been held for okay_frames num frames, and identifies point to draw from'''
        # for 'okay' drawing action, make canvas to store state of line
        if self.canvas is None:
            self.canvas = np.zeros(frame_shape, dtype=np.uint8)

        if _has_gesture(prediction, "ok"):
            self.okay_count += 1
            # get hand landmarks
            for hand in _hands_in_pixels(prediction, frame_shape):
                if math.dist(hand[THUMB_TIP], hand[INDEX_TIP]) < self.okay_px:
                    curr_point = [round(pt) for pt in _midpoint(hand[THUMB_TIP], hand[INDEX_TIP])]

                    if self.okay_point is not None:
                        self.okay_prev = self.okay_point
                    self.okay_point = curr_point
                    
        else:
            self.okay_count = 0
            self.okay_point = None
            self.okay_prev = None

        # only turn drawing on if there's a point to draw from
        # makes sure the coords on the screen dont say just None, None. needs coords
        okay = self.okay_count >= self.okay_frames and self.okay_point is not None
        return okay, [self.okay_prev, self.okay_point]

    def update(self, prediction, frame_shape):
        """Call once per frame with the MediaPipe result. Returns a FrameGestureResult."""
        hands = _hands_in_pixels(prediction, frame_shape)
        pinch = False

        # thumbs up is only checked once the filter is up (rectangle locked or frozen).
        # thumbs up action: stop the masking and filtering by dropping the rectangle
        thumbs_up = False
        if self.locked:
            thumbs_up = self.confirm_thumbs_up(prediction, hands)
            if thumbs_up:
                self.idle_state()

        # no thumbs down while the rectangle is still locking, the hands get read as thumbs down
        thumbs_down = False
        if self.hold_count > 0 and not self.locked:
            self.thumbs_down_count = 0
        else:
            thumbs_down = self.confirm_thumbs_down(prediction, hands)
        namaste_pose = self.is_namaste_pose(hands)
        namaste = self.confirm_namaste(namaste_pose)

        # namaste action: lock a quadrilateral between the hands
        if namaste and not self.locked:
            self.locked = True
            self.mode = "namaste"

        numeric = self.is_numeric(prediction)
        okay, okay_draw_btwn = self.confirm_okay(prediction, frame_shape)

        # box is locked and waiting on the freeze pinch, so we dont allow drawing
        # cause this kept happening when we would lock the filter in namaste
        
        if self.locked and not self.frozen:
            self.okay_blocked = True
        elif self.okay_count == 0:
            self.okay_blocked = False
        if self.okay_blocked:
            okay = False

        # finger count, only set once the vote winner has been held long enough to change the filter, 0 until then
        number = 0
        if self.confirm_numeric(self.vote_numeric(prediction, hands)):
            number = self.last_numeric

        if namaste_pose:
            # hands pressed together 
            self.hold_count = 0
        elif not self.locked:
            self.locked = self.confirm_rectangle(prediction, frame_shape)
            if self.locked:
                self.mode = "rectangle"
        elif not self.frozen:
            pinch = self.confirm_pinch(prediction, frame_shape)
            if pinch:
                self.frozen = True

        # once locked, follow the anchors whenever both hands are visible;
        # if a hand drops out, keep the last rectangle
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

        # namaste corners go out as (x, y) points for the slanted box
        quad = None
        if self.locked and self.quad:
            q = [round(v) for v in self.quad]
            quad = ((q[0], q[1]), (q[2], q[3]), (q[4], q[5]), (q[6], q[7]))

        return FrameGestureResult(state, rect, quad, pinch, thumbs_up, thumbs_down, namaste, numeric, number, okay, okay_draw_btwn, self.canvas)

    def _update_rect(self, a, b):
        if self.mode == "namaste":
            self.quad = self._smooth(self.quad, _namaste_quad(a, b))
            # rect is the box around the slanted shape, for anything that still wants x1, y1, x2, y2
            xs, ys = self.quad[0::2], self.quad[1::2]
            self.rect = (min(xs), min(ys), max(xs), max(ys))
            return

        web_a = _midpoint(a[THUMB_NEAR_WEB], a[INDEX_NEAR_WEB])
        web_b = _midpoint(b[THUMB_NEAR_WEB], b[INDEX_NEAR_WEB])

        # web_{a|b}[0] = horizontal coordinate
        # web_{a|b}[1] = vertical coordinate
        left = min(web_a[0], web_b[0])
        right = max(web_a[0], web_b[0])
        top = min(web_a[1], web_b[1])
        bottom = max(web_a[1], web_b[1])
        self.rect = self._smooth(self.rect, (left, top, right, bottom))

    def _smooth(self, old, new):
        # Move each value from old toward new, and then the smoothing will stop jitter
        if old is None or self.smoothing <= 0:
            return new
        s = self.smoothing
        return tuple(s * o + (1 - s) * n for o, n in zip(old, new))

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

def _mean_gap(a, b, indices):
    """Average distance between the same landmarks on hands a and b."""
    return sum(math.dist(a[i], b[i]) for i in indices) / len(indices)

def _has_thumb_gesture(prediction, hands, name):
    # True if any visible hand is "Thumb_Up" / "Thumb_Down" with its index finger curled.
    for gestures, hand in zip(prediction.gestures, hands):
        # index sticking out means its an L shape, not a real thumbs up/down
        if gestures and gestures[0].category_name == name and not _index_extended(hand):
            return True
    return False

def _index_extended(hand):
    # True if the index finger is sticking out
    return math.dist(hand[WRIST], hand[INDEX_TIP]) > math.dist(hand[WRIST], hand[INDEX_MIDDLE_JOINT])

def _palm_facing(hand):
    # True if the palm is facing the camera, the knuckles are spread out across the hand
    # instead of stacked up in a line like when it's turned sideways
    palm_width = math.dist(hand[INDEX_NEAR_WEB], hand[PINKY_JOINTS[0]])
    return palm_width > math.dist(hand[WRIST], hand[INDEX_NEAR_WEB]) * PALM_FACING_SCALE

def _thumb_tucked(hand):
    # True if the thumb is folded across the palm instead of sticking out.
    pinky_knuckle = hand[PINKY_JOINTS[0]]
    return math.dist(hand[THUMB_TIP], pinky_knuckle) < math.dist(hand[INDEX_NEAR_WEB], pinky_knuckle)

def _thumb_out(hand):
    # True if the thumb is clearly sticking out to the side (like in three2).
    # stricter than just "not tucked", a peace sign with the thumb resting loose by the palm
    # shouldn't count, so the tip has to be THUMB_OUT_SCALE palm widths from the pinky knuckle
    pinky_knuckle = hand[PINKY_JOINTS[0]]
    palm_width = math.dist(hand[INDEX_NEAR_WEB], pinky_knuckle)
    return math.dist(hand[THUMB_TIP], pinky_knuckle) > palm_width * THUMB_OUT_SCALE

def _namaste_quad(a, b):
    # Slanted box with a side along each hand, wrist to middle fingertip, as flat (x, y) * 4 corners.
    # sort left to right so the corners don't cross if mediapipe swaps the hand order
    if a[WRIST][0] + a[MIDDLE_TIP][0] <= b[WRIST][0] + b[MIDDLE_TIP][0]:
        left, right = a, b
    else:
        left, right = b, a
    return (*left[MIDDLE_TIP], *right[MIDDLE_TIP], *right[WRIST], *left[WRIST])

def _midpoint(p, q):
    return ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)