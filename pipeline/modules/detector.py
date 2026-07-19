import cv2
import numpy as np
try:
    from ultralytics import YOLO, SAM
except ImportError:
    pass


def init_model(model_path="best.pt"):
    return YOLO(model_path)


def init_sam(sam_path="sam2.1_l.pt"):
    return SAM(sam_path)


def detect_billboard(model, frame, sam_model=None):
    results = model(frame, verbose=False)
    if not results or len(results[0]) == 0:
        raise ValueError("No billboard detected in the frame.")

    r = results[0]

    if sam_model is not None:
        if hasattr(r, 'boxes') and r.boxes is not None and len(r.boxes) > 0:
            box = r.boxes.xyxy[0].cpu().numpy()
        elif hasattr(r, 'obb') and r.obb is not None and len(r.obb) > 0:
            corners = r.obb.xyxyxyxy[0].cpu().numpy()
            x1, y1 = np.min(corners, axis=0)
            x2, y2 = np.max(corners, axis=0)
            box = [x1, y1, x2, y2]
        else:
            raise ValueError("YOLO did not find a bounding box to prompt SAM with.")

        sam_results = sam_model(frame, bboxes=box, verbose=False)
        sam_r = sam_results[0]

        if sam_r.masks is None or len(sam_r.masks) == 0:
            raise ValueError("SAM failed to generate a mask.")

        polygon = sam_r.masks.xy[0].astype(np.int32)
        mask_binary = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask_binary, [polygon], 1)
        return polygon, mask_binary

    elif r.masks is not None and len(r.masks) > 0:
        polygon = r.masks.xy[0].astype(np.int32)
        mask_binary = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask_binary, [polygon], 1)
        return polygon, mask_binary

    elif hasattr(r, 'obb') and r.obb is not None and len(r.obb) > 0:
        corners = r.obb.xyxyxyxy[0].cpu().numpy().astype(np.int32)
        mask_binary = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask_binary, [corners], 1)
        return corners, mask_binary

    elif hasattr(r, 'boxes') and r.boxes is not None and len(r.boxes) > 0:
        box = r.boxes.xyxy[0].cpu().numpy().astype(np.int32)
        x1, y1, x2, y2 = box
        corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
        mask_binary = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask_binary, [corners], 1)
        return corners, mask_binary

    else:
        raise ValueError("YOLO output is missing masks, OBB, or bounding boxes.")
