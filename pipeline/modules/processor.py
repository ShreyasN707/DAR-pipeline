import cv2
import numpy as np
from modules.loader import *
from modules.geometry import *
from modules.warp import *
from modules.blend import *
from modules.lights import *
from modules.smoother import BillboardSmoother

_corner_smoother = BillboardSmoother(max_missing=15)

_prev_gray = None
_track_pts = None
_billboard_pts = None
_frame_count = 0


def reset_smoother():
    global _prev_gray, _track_pts, _billboard_pts, _frame_count
    _corner_smoother.reset()
    _prev_gray = None
    _track_pts = None
    _billboard_pts = None
    _frame_count = 0


def rebuild_mask_from_corners(corners, shape):
    mask = np.zeros(shape[:2], dtype=np.uint8)
    poly = corners.astype(np.int32)
    cv2.fillPoly(mask, [poly], 1)
    return mask


def get_tracking_data(frame, detector_model, sam_model):
    global _prev_gray, _track_pts, _billboard_pts, _frame_count
    from modules.detector import detect_billboard

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _frame_count += 1

    run_yolo = (
        _prev_gray is None or
        _track_pts is None or
        len(_track_pts) < 10 or
        _frame_count % 15 == 0
    )

    raw_polygon = None
    mask_binary = None

    if run_yolo:
        try:
            pts, mask_binary = detect_billboard(detector_model, frame, sam_model)
            _billboard_pts = get_4_corners(pts)
            raw_polygon = _billboard_pts
            feature_mask = mask_binary.copy()
            pts_to_track = cv2.goodFeaturesToTrack(
                gray, maxCorners=100, qualityLevel=0.01, minDistance=10, mask=feature_mask
            )
            if pts_to_track is not None:
                _track_pts = pts_to_track.reshape(-1, 1, 2)
                _prev_gray = gray.copy()
            else:
                _track_pts = None
        except Exception:
            if _prev_gray is not None and _track_pts is not None:
                run_yolo = False
            else:
                smoothed_pts = _corner_smoother.update(None)
                if smoothed_pts is None:
                    return None, None
                mask_binary = rebuild_mask_from_corners(smoothed_pts, frame.shape)
                return smoothed_pts, mask_binary

    if not run_yolo and _prev_gray is not None and _track_pts is not None:
        next_pts, status, err = cv2.calcOpticalFlowPyrLK(
            _prev_gray, gray, _track_pts, None,
            winSize=(21, 21), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
        )
        valid_prev = _track_pts[status == 1]
        valid_next = next_pts[status == 1]

        if len(valid_next) >= 4:
            H, inliers = cv2.findHomography(valid_prev, valid_next, cv2.RANSAC, 5.0)
            if H is not None:
                corners_reshaped = _billboard_pts.reshape(-1, 1, 2)
                new_corners = cv2.perspectiveTransform(corners_reshaped, H)
                _billboard_pts = new_corners.reshape(4, 2)
                raw_polygon = _billboard_pts
                mask_binary = rebuild_mask_from_corners(_billboard_pts, frame.shape)
                _track_pts = valid_next[inliers.ravel() == 1].reshape(-1, 1, 2)
                _prev_gray = gray.copy()
            else:
                _track_pts = None
        else:
            _track_pts = None

    if raw_polygon is not None:
        smoothed_pts = _corner_smoother.update(_billboard_pts)
        warp_polygon = raw_polygon if raw_polygon is not None else smoothed_pts
        if mask_binary is None and smoothed_pts is not None:
            mask_binary = rebuild_mask_from_corners(smoothed_pts, frame.shape)
    else:
        smoothed_pts = _corner_smoother.update(None)
        warp_polygon = smoothed_pts
        if smoothed_pts is not None:
            mask_binary = rebuild_mask_from_corners(smoothed_pts, frame.shape)

    return warp_polygon, mask_binary


def apply_realism_passes(frame, ad, warp_polygon, mask_binary):
    if warp_polygon is None or mask_binary is None:
        return frame
    mask = prepare_mask(mask_binary, frame.shape)
    warped_ad = warp_ad_to_billboard(ad, warp_polygon, frame.shape, mask_binary=mask)
    illum_map = compute_illum_map(frame, mask)
    warped_ad = apply_illumination(warped_ad, illum_map, mask)
    warped_ad = match_blur(warped_ad, frame, mask)
    warped_ad = match_noise(warped_ad, frame, mask)
    warped_ad = match_contrast(frame, warped_ad, mask)
    warped_ad = match_color_temperature(frame, warped_ad, mask)
    warped_ad = match_brightness(frame, warped_ad, mask)
    return feather_edges(frame, warped_ad, mask)


def process_image(frame, ad, detector_model, sam_model):
    warp_polygon, mask_binary = get_tracking_data(frame, detector_model, sam_model)
    return apply_realism_passes(frame, ad, warp_polygon, mask_binary)
