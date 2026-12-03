import cv2
import numpy as np

def vignette(frame):
    height, width = frame.shape[:2]
    X_kernel = cv2.getGaussianKernel(width, width / 3)
    Y_kernel = cv2.getGaussianKernel(height, height / 3)
    main_kernel = Y_kernel * X_kernel.T
    mask = main_kernel / main_kernel.max()
    img_vignette = np.copy(frame)

    for i in range(3):
        img_vignette[:, :, i] = img_vignette[:, :, i] * mask

    return img_vignette

def thermal(frame):
    # convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # blur image slightly before applying the map; removes noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    # apply colormap
    return cv2.applyColorMap(blurred, cv2.COLORMAP_JET)

def chrome(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # key intensity stops (0 to 255) and their BGR colors
    stops = [0, 60, 120, 128, 145, 210, 255]
    colors_bgr = [
        [20, 10, 5],       # dark shadow
        [110, 70, 40],     # deep metallic blue
        [230, 210, 190],   # right reflection before horizon
        [255, 255, 255],   # sharp white horizon highlight
        [60, 40, 20],      # sharp dark horizon dip
        [220, 190, 150],   # sky reflection
        [255, 255, 255]    # specular white highlight
    ]
    
    lut = np.zeros((256, 1, 3), dtype=np.uint8)
    for c in range(3):
        lut[:, 0, c] = np.interp(np.arange(256), stops, [col[c] for col in colors_bgr])

    return cv2.applyColorMap(gray, lut)

# adapted from https://stackoverflow.com/questions/55508615/how-to-pixelate-image-using-opencv-in-python
def pixelate(frame):
    height, width = frame.shape[:2]
    # desired "pixelated" size
    w, h = (64, 64)
    # resize input to "pixelated" size
    temp = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)
    # resize using nearest pixel interpolation
    return cv2.resize(temp, (width, height), interpolation=cv2.INTER_NEAREST)

def inferno(frame):
    # convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # blur image slightly before applying the map; removes noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    # apply colormap
    return cv2.applyColorMap(blurred, cv2.COLORMAP_INFERNO)