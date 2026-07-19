import asyncio
import base64
import json
import os
import sys
import shutil

import cv2

from .config import settings
from .job_manager import Job, JobStatus


def _ensure_pipeline_on_path() -> None:
    pipeline_dir = settings.PIPELINE_DIR
    if pipeline_dir not in sys.path:
        sys.path.insert(0, pipeline_dir)


def _encode_frame(frame_path: str) -> str:
    img = cv2.imread(frame_path)
    if img is None:
        return ""
    img_small = cv2.resize(img, (640, 360))
    _, buf = cv2.imencode(".jpg", img_small, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return base64.b64encode(buf).decode()


def _emit(job: Job, payload: dict) -> None:
    job.loop.call_soon_threadsafe(job.queue.put_nowait, json.dumps(payload))


def run_job(job: Job, video_path: str, ad_path: str) -> None:
    """
    Runs the full pipeline for a job, emitting SSE-compatible JSON strings
    into job.queue as it progresses.
    Intended to be executed via asyncio.to_thread.
    """
    _ensure_pipeline_on_path()

    from modules.detector import init_model, init_sam
    from modules.loader import load_ad
    from modules.processor import get_tracking_data, apply_realism_passes, reset_smoother

    job_dir = os.path.join(settings.UPLOAD_DIR, job.job_id)
    frames_dir = os.path.join(job_dir, "frames_in")
    output_frames_dir = os.path.join(job_dir, "frames_out")
    output_video = os.path.join(job_dir, "output.mp4")

    os.makedirs(frames_dir, exist_ok=True)
    os.makedirs(output_frames_dir, exist_ok=True)

    try:
        job.status = JobStatus.RUNNING

        _emit(job, {"type": "progress", "stage": "Loading models...", "pct": 2})
        detector_model = init_model(os.path.join(settings.PIPELINE_DIR, settings.MODEL_PATH))
        sam_model = init_sam(os.path.join(settings.PIPELINE_DIR, settings.SAM_PATH))

        _emit(job, {"type": "progress", "stage": "Extracting frames...", "pct": 5})

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            cv2.imwrite(
                os.path.join(frames_dir, f"frame_{idx:06d}.png"),
                frame,
                [cv2.IMWRITE_PNG_COMPRESSION, 1],
            )
            idx += 1
        cap.release()

        _emit(job, {"type": "progress", "stage": f"Extracted {idx} frames. Starting processing...", "pct": 15})

        ad = load_ad(ad_path)
        reset_smoother()

        valid_exts = (".jpg", ".jpeg", ".png")
        frame_names = sorted(
            [f for f in os.listdir(frames_dir) if f.lower().endswith(valid_exts)],
            key=lambda f: (len(f), f),
        )
        total = len(frame_names)

        PREVIEW_EVERY = max(1, total // 20)

        for i, frame_name in enumerate(frame_names):
            img = cv2.imread(os.path.join(frames_dir, frame_name))
            if img is None:
                continue
            warp_poly, mask_bin = get_tracking_data(img, detector_model, sam_model)
            output = apply_realism_passes(img, ad, warp_poly, mask_bin)
            out_path = os.path.join(output_frames_dir, frame_name)
            cv2.imwrite(out_path, output)

            pct = 15 + int((i + 1) / total * 70)
            if (i + 1) % PREVIEW_EVERY == 0 or i == 0 or i == total - 1:
                _emit(job, {
                    "type": "frame_progress",
                    "stage": f"Processing frame {i + 1} of {total}...",
                    "pct": pct,
                    "frame": _encode_frame(out_path),
                })
            else:
                _emit(job, {
                    "type": "progress",
                    "stage": f"Processing frame {i + 1} of {total}...",
                    "pct": pct,
                })

        _emit(job, {"type": "progress", "stage": "Compiling output video...", "pct": 88})

        out_frame_names = sorted(
            [f for f in os.listdir(output_frames_dir) if f.lower().endswith(valid_exts)],
            key=lambda f: (len(f), f),
        )
        if not out_frame_names:
            raise RuntimeError("No output frames found to compile.")

        import imageio
        writer = imageio.get_writer(output_video, fps=fps, codec='libx264', macro_block_size=None)
        
        for fn in out_frame_names:
            img = cv2.imread(os.path.join(output_frames_dir, fn))
            if img is not None:
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                writer.append_data(img_rgb)
        writer.close()

        job.status = JobStatus.DONE
        job.output_path = output_video
        _emit(job, {"type": "done", "job_id": job.job_id, "pct": 100})

    except Exception as exc:
        job.status = JobStatus.ERROR
        job.error = str(exc)
        _emit(job, {"type": "error", "msg": str(exc)})
    finally:
        shutil.rmtree(frames_dir, ignore_errors=True)
        shutil.rmtree(output_frames_dir, ignore_errors=True)
