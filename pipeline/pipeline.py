import cv2
import os
import shutil

from modules.detector import init_model, init_sam
from modules.loader import load_ad
from modules.processor import get_tracking_data, apply_realism_passes

MODEL_PATH = "best.pt"
SAM_PATH = "sam2.1_l.pt"

FRAMES_DIR = "video_frames"
OUTPUT_FRAMES_DIR = "video_output/frames"
OUTPUT_VIDEO = "video_output/compiled_output.mp4"

_detector_model = None
_sam_model = None


def _load_models():
    global _detector_model, _sam_model
    if _detector_model is None:
        _detector_model = init_model(MODEL_PATH)
    if _sam_model is None:
        _sam_model = init_sam(SAM_PATH)


def extract_frames(video_path):
    os.makedirs(FRAMES_DIR, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"[ERROR] Cannot open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"[INFO] Extracting {total} frames at {fps} FPS from {video_path}")
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        path = os.path.join(FRAMES_DIR, f"frame_{idx:06d}.png")
        cv2.imwrite(path, frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        idx += 1
    cap.release()
    print(f"[SUCCESS] Extracted {idx} frames to {FRAMES_DIR}")
    return fps


def process_frames(ad_path):
    _load_models()
    ad = load_ad(ad_path)
    os.makedirs(OUTPUT_FRAMES_DIR, exist_ok=True)
    valid_exts = ('.jpg', '.jpeg', '.png')
    frames = sorted(
        [f for f in os.listdir(FRAMES_DIR) if f.lower().endswith(valid_exts)],
        key=lambda f: (len(f), f)
    )
    total = len(frames)
    print(f"[INFO] Processing {total} frames sequentially...")
    for idx, frame_name in enumerate(frames):
        img = cv2.imread(os.path.join(FRAMES_DIR, frame_name))
        warp_poly, mask_bin = get_tracking_data(img, _detector_model, _sam_model)
        output = apply_realism_passes(img, ad, warp_poly, mask_bin)
        cv2.imwrite(os.path.join(OUTPUT_FRAMES_DIR, frame_name), output)
        print(f"--[{idx + 1}/{total}] Processed {frame_name}")
    print("[SUCCESS] Frame processing complete.")


def compile_video(fps=30.0):
    valid_exts = ('.jpg', '.jpeg', '.png')
    frames = sorted(
        [f for f in os.listdir(OUTPUT_FRAMES_DIR) if f.lower().endswith(valid_exts)],
        key=lambda f: (len(f), f)
    )
    if not frames:
        print("[ERROR] No frames found to compile.")
        return
    first = cv2.imread(os.path.join(OUTPUT_FRAMES_DIR, frames[0]))
    h, w = first.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (w, h))
    print(f"--Compiling {len(frames)} frames into {OUTPUT_VIDEO} at {fps} FPS...")
    for i, frame_name in enumerate(frames):
        img = cv2.imread(os.path.join(OUTPUT_FRAMES_DIR, frame_name))
        if img is not None:
            out.write(img)
        if (i + 1) % 50 == 0:
            print(f"-- Compiled {i + 1}/{len(frames)} frames...")
    out.release()
    print(f"[SUCCESS] Video saved to {OUTPUT_VIDEO}")


def cleanup():
    import modules.processor as processor
    print(f"[INFO] Cleaning up workspace...")
    for d in [FRAMES_DIR, OUTPUT_FRAMES_DIR]:
        if os.path.exists(d):
            try:
                shutil.rmtree(d)
            except Exception as e:
                print(f"[WARNING] Failed to delete {d}: {e}")
        os.makedirs(d, exist_ok=True)
    if os.path.exists(OUTPUT_VIDEO):
        try:
            os.remove(OUTPUT_VIDEO)
        except Exception as e:
            print(f"[WARNING] Failed to delete {OUTPUT_VIDEO}: {e}")
    processor.reset_smoother()
    print("[SUCCESS] Workspace ready.")


def run(video_path, ad_path):
    print(f"\n{'='*40}")
    print(f"PIPELINE RUN: {video_path} + {ad_path}")
    print(f"{'='*40}")
    cleanup()
    if not os.path.exists(video_path):
        print(f"[ERROR] Input video missing: {video_path}")
        return
    if not os.path.exists(ad_path):
        print(f"[ERROR] Input ad missing: {ad_path}")
        return
    print(f"-----STAGE 1 Extracting frames")
    fps = extract_frames(video_path)
    print(f"-----STAGE 2 Processing frames")
    process_frames(ad_path)
    print(f"-----STAGE 3 Compiling video")
    compile_video(fps=fps)
    print(f"[FINISHED] Result saved to {OUTPUT_VIDEO}")


if __name__ == "__main__":
    INPUT_VIDEO_PATH = "video_input/demo_test10.mp4"
    INPUT_AD_PATH = "AD_inputs/ad2.jpeg"
    run(INPUT_VIDEO_PATH, INPUT_AD_PATH)
