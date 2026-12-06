import cv2
import numpy as np
import cv2

#function to apply rectangular mask using coordinate of top corner of rectangle and bottom corner
def rectangle_mask(frame, x, y, x2, y2):
    h, w = frame.shape[:2]

    #find top and bottom and left vs right
    x, x2 = sorted((x, x2))
    y, y2 = sorted((y, y2))

    #corners max at image boundaries
    x1 = max(0, min(w, round(x)))
    y1 = max(0, min(h, round(y)))
    x2 = max(0, min(w, round(x2)))
    y2 = max(0, min(h, round(y2)))

    mask = np.zeros((h, w), dtype=np.uint8)
    mask[y1:y2, x1:x2] = 255
    return mask

#function to apply a mask in any 4 sided shape, used for the slanted namaste box
def polygon_mask(frame, points):
    h, w = frame.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [np.array(points, dtype=np.int32)], 255)
    return mask

#apply filter to frame within mask using any filter function
def apply_filter(frame, mask, filter_func):
    filtered = filter_func(frame.copy())
    output = frame.copy()
    selected = mask != 0
    
    output[selected] = filtered[selected]
    return output

def okay_draw_line(frame, canvas, prev, curr):
    cv2.line(canvas, prev, curr, (0, 255, 0), 5)
    return canvas

def overlay_canvas(frame, canvas):
    # make 2D boolean mask of shpe (height, width) and checks axis=2 (the color channel axis)
    px_with_line = np.any(canvas, axis=2)

    # make a copy of frame to mask so only pixels that were drawn on get altered
    output = frame.copy()
    output[px_with_line] = canvas[px_with_line]

    return output