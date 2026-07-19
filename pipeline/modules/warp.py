# modules/warp.py
import numpy as np
import cv2


def _map_to_ad(pt, pts, ad_shape):
    # Map a frame-space point to normalized UV coordinates in ad image space
    h_ad, w_ad = ad_shape[:2]
    x_min, x_max = np.min(pts[:, 0]), np.max(pts[:, 0])
    y_min, y_max = np.min(pts[:, 1]), np.max(pts[:, 1])
    u = (pt[0] - x_min) / (x_max - x_min + 1e-6)
    v = (pt[1] - y_min) / (y_max - y_min + 1e-6)
    return [int(u * w_ad), int(v * h_ad)]


def _get_mesh(pts, mask_binary, frame_shape):
    # Build Delaunay triangulation mesh filtered strictly to the billboard mask
    h_base, w_base = frame_shape[:2]
    rect = (0, 0, w_base, h_base)
    subdiv = cv2.Subdiv2D(rect)
    for pt in pts:
        x, y = float(np.clip(pt[0], 0, w_base - 1)), float(np.clip(pt[1], 0, h_base - 1))
        subdiv.insert((x, y))
    triangle_list = subdiv.getTriangleList()
    valid_triangles = []
    for t in triangle_list:
        pt1 = [int(t[0]), int(t[1])]
        pt2 = [int(t[2]), int(t[3])]
        pt3 = [int(t[4]), int(t[5])]
        # Bounds check
        if not (0 <= pt1[0] < w_base and 0 <= pt1[1] < h_base and
                0 <= pt2[0] < w_base and 0 <= pt2[1] < h_base and
                0 <= pt3[0] < w_base and 0 <= pt3[1] < h_base):
            continue
        # Centroid inside mask check
        cx = (pt1[0] + pt2[0] + pt3[0]) // 3
        cy = (pt1[1] + pt2[1] + pt3[1]) // 3
        if mask_binary[cy, cx] == 0:
            continue
        valid_triangles.append(t)
    return valid_triangles


def warp_ad_to_billboard(ad, dst_pts, frame_shape, mask_binary=None):
    # Temporarily disabled triangulation. Always use Homography.
    h, w = ad.shape[:2]
    src_pts = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(src_pts, dst_pts.astype(np.float32))
    return cv2.warpPerspective(ad, matrix, (frame_shape[1], frame_shape[0]))


def _triangulate_warp(ad, pts, mask_binary, frame_shape):
    # Full Delaunay triangulation warp — returns float32 canvas ready for realism pass
    h_base, w_base = frame_shape[:2]
    x, y, bw, bh = cv2.boundingRect(pts.astype(np.int32))
    ad_canvas = np.zeros((h_base, w_base, 3), dtype=np.uint8)

    triangle_list = _get_mesh(pts, mask_binary, frame_shape)

    for t in triangle_list:
        pt1 = [int(t[0]), int(t[1])]
        pt2 = [int(t[2]), int(t[3])]
        pt3 = [int(t[4]), int(t[5])]

        dst_tri = np.float32([pt1, pt2, pt3])
        src_tri = np.float32([
            _map_to_ad(pt1, pts, ad.shape),
            _map_to_ad(pt2, pts, ad.shape),
            _map_to_ad(pt3, pts, ad.shape),
        ])

        # Localize to bounding box to reduce warp resolution cost
        dst_tri_local = dst_tri - [x, y]

        tri_mask = np.zeros((bh, bw), dtype=np.uint8)
        cv2.fillPoly(tri_mask, [dst_tri_local.astype(np.int32)], 255)

        M = cv2.getAffineTransform(src_tri, dst_tri_local.astype(np.float32))
        warped_tri = cv2.warpAffine(ad, M, (bw, bh))

        canvas_roi = ad_canvas[y:y + bh, x:x + bw]
        cv2.copyTo(warped_tri, mask=tri_mask, dst=canvas_roi)

    return ad_canvas
