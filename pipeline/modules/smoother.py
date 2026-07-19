import numpy as np
import cv2


def order_corners(pts: np.ndarray) -> np.ndarray:
    pts = pts.reshape(4, 2).astype(np.float32)
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


class BillboardSmoother:
    def __init__(self, max_missing=10):
        self.max_missing = max_missing
        self.missing_count = 0
        self.initialized = False

        self.kf_c = cv2.KalmanFilter(4, 2)
        self.kf_c.transitionMatrix = np.eye(4, dtype=np.float32)
        self.kf_c.transitionMatrix[0, 2] = 1.0
        self.kf_c.transitionMatrix[1, 3] = 1.0
        self.kf_c.measurementMatrix = np.zeros((2, 4), dtype=np.float32)
        self.kf_c.measurementMatrix[0, 0] = 1.0
        self.kf_c.measurementMatrix[1, 1] = 1.0
        self.kf_c.processNoiseCov = np.eye(4, dtype=np.float32) * 1e-2
        self.kf_c.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1e-1
        err_cov_c = np.eye(4, dtype=np.float32)
        err_cov_c[2:, 2:] *= 1e-3
        self.kf_c.errorCovPost = err_cov_c

        self.kf_o = cv2.KalmanFilter(16, 8)
        self.kf_o.transitionMatrix = np.eye(16, dtype=np.float32)
        for i in range(8):
            self.kf_o.transitionMatrix[i, i + 8] = 1.0
        self.kf_o.measurementMatrix = np.zeros((8, 16), dtype=np.float32)
        for i in range(8):
            self.kf_o.measurementMatrix[i, i] = 1.0
        self.kf_o.processNoiseCov = np.eye(16, dtype=np.float32) * 1e-5
        self.kf_o.measurementNoiseCov = np.eye(8, dtype=np.float32) * 1e-1
        err_cov_o = np.eye(16, dtype=np.float32)
        err_cov_o[8:, 8:] *= 1e-3
        self.kf_o.errorCovPost = err_cov_o

    def reset(self):
        self.initialized = False
        self.missing_count = 0
        # Re-zero the Kalman Filters
        self.kf_c.statePost = np.zeros((4, 1), dtype=np.float32)
        self.kf_o.statePost = np.zeros((16, 1), dtype=np.float32)

    def update(self, detected_corners):
        if detected_corners is None:
            self.missing_count += 1
            if not self.initialized or self.missing_count > self.max_missing:
                self.initialized = False
                return None
            pred_c = self.kf_c.predict()
            pred_o = self.kf_o.predict()
            cx, cy = pred_c[0, 0], pred_c[1, 0]
            offsets = pred_o[:8].reshape(4, 2)
            return offsets + [cx, cy]

        self.missing_count = 0
        raw_corners = order_corners(detected_corners)
        centroid = raw_corners.mean(axis=0)
        offsets = raw_corners - centroid
        meas_c = centroid.reshape(2, 1).astype(np.float32)
        meas_o = offsets.reshape(8, 1).astype(np.float32)

        if not self.initialized:
            state_c = np.zeros((4, 1), dtype=np.float32)
            state_c[:2] = meas_c
            self.kf_c.statePre = state_c
            self.kf_c.statePost = state_c
            state_o = np.zeros((16, 1), dtype=np.float32)
            state_o[:8] = meas_o
            self.kf_o.statePre = state_o
            self.kf_o.statePost = state_o
            self.initialized = True
            return raw_corners

        self.kf_c.predict()
        self.kf_o.predict()
        corr_c = self.kf_c.correct(meas_c)
        corr_o = self.kf_o.correct(meas_o)
        cx, cy = corr_c[0, 0], corr_c[1, 0]
        smooth_offsets = corr_o[:8].reshape(4, 2)
        return smooth_offsets + [cx, cy]
