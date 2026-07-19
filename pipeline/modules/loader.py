# modules/loader.py
import cv2
import numpy as np


def load_frame(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Image not found at path: {path}")
    return img


def load_ad(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Image not found at path: {path}")
    return img


def load_points(path):
    return np.load(path)


def load_mask(path):
    return np.load(path)
