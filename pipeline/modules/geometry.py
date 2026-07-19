import numpy as np
import cv2


def order_points(pts):
    pts = pts.reshape(-1, 2)
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def get_4_corners(pts):
    contour = pts.reshape(-1, 1, 2).astype(np.int32)
    for eps_factor in np.linspace(0.005, 0.1, 100):
        epsilon = eps_factor * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        if len(approx) == 4:
            return order_points(approx.reshape(4, 2).astype(np.float32))
    rect = cv2.minAreaRect(contour)
    box = cv2.boxPoints(rect)
    return order_points(box.reshape(4, 2).astype(np.float32))
