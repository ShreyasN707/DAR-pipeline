import cv2
import numpy as np


def prepare_mask(mask_binary, frame_shape):
    return (mask_binary * 255).astype(np.uint8)


def make_odd(n):
    return n if n % 2 == 1 else n + 1


def _extrapolate_ad_colours(warped_ad, mask, px):
    k = make_odd(px * 4 + 1)
    eps = 1e-6
    ad_f = warped_ad.astype(np.float32)
    mask_f = (mask > 0).astype(np.float32)
    mask_3ch = np.stack([mask_f, mask_f, mask_f], axis=2)
    numerator = cv2.GaussianBlur(ad_f * mask_3ch, (k, k), 0)
    denominator = cv2.GaussianBlur(mask_f, (k, k), 0)
    denom_3ch = np.stack([denominator + eps] * 3, axis=2)
    extrapolated = numerator / denom_3ch
    out = ad_f.copy()
    outside = mask_f == 0
    out[outside] = extrapolated[outside]
    return np.clip(out, 0, 255).astype(np.uint8)


def feather_edges(frame, warped_ad, mask, FEATHER_PX=2):
    kernel_size = FEATHER_PX * 2 + 1
    mask_blur = cv2.GaussianBlur(mask, (kernel_size, kernel_size), 0)
    alpha = mask_blur.astype(np.float32) / 255.0
    alpha_3ch = np.stack([alpha, alpha, alpha], axis=-1)
    warped_ad_ext = _extrapolate_ad_colours(warped_ad, mask, FEATHER_PX)
    ad_f = warped_ad_ext.astype(np.float32)
    result = ad_f * alpha_3ch + frame.astype(np.float32) * (1.0 - alpha_3ch)
    return result.astype(np.uint8)
