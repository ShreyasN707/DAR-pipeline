import cv2
import numpy as np

BORDER_PX = 20
BLEND_STRENGTH = 0.5
COLOR_TEMP_STRENGTH = 0.45
CONTRAST_STRENGTH = 0.44
ILLUM_STRENGTH = 0.1
ILLUM_BLUR_FRACTION = 0.27
NOISE_STRENGTH = 0.6


def get_ring_mask(mask: np.ndarray) -> np.ndarray:
    kernel = np.ones((BORDER_PX, BORDER_PX), np.uint8)
    dilated_mask = cv2.dilate(mask, kernel, iterations=1)
    return cv2.subtract(dilated_mask, mask)


def compute_illum_map(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    illum_map = np.ones((h, w), dtype=np.float32)
    x, y, bw, bh = cv2.boundingRect(mask)
    if bw == 0 or bh == 0:
        return illum_map
    roi = frame[y:y + bh, x:x + bw]
    roi_mask = mask[y:y + bh, x:x + bw]
    diagonal = np.sqrt(bw ** 2 + bh ** 2)
    k = int(diagonal * ILLUM_BLUR_FRACTION)
    k = max(11, k)
    if k % 2 == 0:
        k += 1
    blurred_roi = cv2.GaussianBlur(roi, (k, k), 0)
    masked_pixels = blurred_roi[roi_mask == 255]
    if masked_pixels.size == 0:
        return illum_map
    mean_color = masked_pixels.mean(axis=0)
    norm_roi = blurred_roi.astype(np.float32) / (mean_color + 1e-6)
    luminance = norm_roi[:, :, 0] * 0.114 + norm_roi[:, :, 1] * 0.587 + norm_roi[:, :, 2] * 0.299
    illum_map[y:y + bh, x:x + bw] = luminance
    return illum_map


def apply_illumination(warped_ad: np.ndarray, illum_map: np.ndarray, mask: np.ndarray) -> np.ndarray:
    blended = 1.0 + (illum_map - 1.0) * ILLUM_STRENGTH
    blended = np.clip(blended, 0.2, 2.5)
    warped_hsv = cv2.cvtColor(warped_ad, cv2.COLOR_BGR2HSV).astype(np.float32)
    v_channel = warped_hsv[:, :, 2]
    v_channel[mask == 255] = np.clip(v_channel[mask == 255] * blended[mask == 255], 0, 255)
    warped_hsv[:, :, 2] = v_channel
    return cv2.cvtColor(warped_hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def match_brightness(frame: np.ndarray, warped_ad: np.ndarray, mask: np.ndarray) -> np.ndarray:
    ring_mask = get_ring_mask(mask)
    ring_pixels = frame[ring_mask == 255]
    ad_pixels = warped_ad[mask == 255]
    if ring_pixels.size == 0 or ad_pixels.size == 0:
        return warped_ad
    ring_px = ring_pixels.reshape(1, -1, 3).astype(np.uint8)
    ring_v = cv2.cvtColor(ring_px, cv2.COLOR_BGR2HSV)[0, :, 2]
    scene_v = float(ring_v.mean())
    ad_px = ad_pixels.reshape(1, -1, 3).astype(np.uint8)
    ad_v_channel = cv2.cvtColor(ad_px, cv2.COLOR_BGR2HSV)[0, :, 2]
    ad_v = float(ad_v_channel.mean())
    if ad_v < 1.0:
        return warped_ad
    raw_ratio = scene_v / ad_v
    adjusted_ratio = raw_ratio * BLEND_STRENGTH + 1.0 * (1.0 - BLEND_STRENGTH)
    ratio = float(np.clip(adjusted_ratio, 0.4, 2.5))
    warped_hsv = cv2.cvtColor(warped_ad, cv2.COLOR_BGR2HSV).astype(np.float32)
    warped_hsv[:, :, 2][mask == 255] = np.clip(warped_hsv[:, :, 2][mask == 255] * ratio, 0, 255)
    return cv2.cvtColor(warped_hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def match_color_temperature(frame: np.ndarray, warped_ad: np.ndarray, mask: np.ndarray) -> np.ndarray:
    ring_mask = get_ring_mask(mask)
    scene_px = frame[ring_mask == 255]
    ad_px = warped_ad[mask == 255]
    if scene_px.size == 0 or ad_px.size == 0:
        return warped_ad
    scene_px = scene_px.reshape(1, -1, 3).astype(np.uint8)
    ad_px = ad_px.reshape(1, -1, 3).astype(np.uint8)
    scene_lab = cv2.cvtColor(scene_px, cv2.COLOR_BGR2LAB)[0]
    ad_lab = cv2.cvtColor(ad_px, cv2.COLOR_BGR2LAB)[0]
    shift_a = (scene_lab[:, 1].mean() - ad_lab[:, 1].mean()) * COLOR_TEMP_STRENGTH
    shift_b = (scene_lab[:, 2].mean() - ad_lab[:, 2].mean()) * COLOR_TEMP_STRENGTH
    warped_lab = cv2.cvtColor(warped_ad, cv2.COLOR_BGR2LAB).astype(np.float32)
    warped_lab[:, :, 1][mask == 255] = np.clip(warped_lab[:, :, 1][mask == 255] + shift_a, 0, 255)
    warped_lab[:, :, 2][mask == 255] = np.clip(warped_lab[:, :, 2][mask == 255] + shift_b, 0, 255)
    return cv2.cvtColor(warped_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def match_contrast(frame: np.ndarray, warped_ad: np.ndarray, mask: np.ndarray) -> np.ndarray:
    ring_mask = get_ring_mask(mask)
    scene_px = frame[ring_mask == 255].reshape(1, -1, 3).astype(np.uint8)
    ad_px = warped_ad[mask == 255].reshape(1, -1, 3).astype(np.uint8)
    if scene_px.size == 0 or ad_px.size == 0:
        return warped_ad
    scene_v = cv2.cvtColor(scene_px, cv2.COLOR_BGR2HSV)[0, :, 2]
    ad_v = cv2.cvtColor(ad_px, cv2.COLOR_BGR2HSV)[0, :, 2]
    ad_std = ad_v.std()
    if ad_std < 1.0:
        return warped_ad
    ratio = scene_v.std() / ad_std
    adjusted_ratio = ratio * CONTRAST_STRENGTH + 1.0 * (1.0 - CONTRAST_STRENGTH)
    warped_hsv = cv2.cvtColor(warped_ad, cv2.COLOR_BGR2HSV).astype(np.float32)
    v_chan = warped_hsv[:, :, 2]
    pixels_v = v_chan[mask == 255]
    mean_v = pixels_v.mean()
    v_chan[mask == 255] = np.clip(mean_v + (pixels_v - mean_v) * adjusted_ratio, 0, 255)
    return cv2.cvtColor(warped_hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def measure_blur(frame: np.ndarray, mask: np.ndarray) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    billboard_lap = laplacian[mask == 255]
    var_billboard = float(billboard_lap.var()) if billboard_lap.size > 0 else 500.0
    ring_mask = get_ring_mask(mask)
    ambient_lap = laplacian[ring_mask == 255]
    var_ambient = float(ambient_lap.var()) if ambient_lap.size > 0 else var_billboard
    return (var_ambient * 0.5) + (var_billboard * 0.5)


def variance_to_kernel(variance: float) -> int:
    if variance > 500:
        return 1
    elif variance > 200:
        return 3
    elif variance > 80:
        return 5
    elif variance > 30:
        return 7
    else:
        return 11


def match_blur(warped_ad: np.ndarray, frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    kernel = variance_to_kernel(measure_blur(frame, mask))
    if kernel <= 1:
        return warped_ad
    blurred_ad = cv2.GaussianBlur(warped_ad, (kernel, kernel), 0)
    result = warped_ad.copy()
    result[mask == 255] = blurred_ad[mask == 255]
    return result


def match_noise(warped_ad: np.ndarray, frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    ring_mask = get_ring_mask(mask)
    x, y, w, h = cv2.boundingRect(ring_mask)
    if w == 0 or h == 0:
        return warped_ad
    frame_roi = frame[y:y + h, x:x + w]
    ring_roi = ring_mask[y:y + h, x:x + w]
    blur_roi = cv2.GaussianBlur(frame_roi, (3, 3), 0)
    noise_layer = frame_roi.astype(np.float32) - blur_roi.astype(np.float32)
    ring_noise = noise_layer[ring_roi == 255]
    if ring_noise.size == 0:
        return warped_ad
    std = ring_noise.std(axis=0)
    if std.max() < 0.5:
        return warped_ad
    generated_noise = np.random.normal(loc=0.0, scale=std * NOISE_STRENGTH, size=warped_ad.shape)
    noisy_ad = warped_ad.copy()
    noisy_ad[mask == 255] = np.clip(
        warped_ad[mask == 255].astype(np.float32) + generated_noise[mask == 255], 0, 255
    ).astype(np.uint8)
    return noisy_ad
