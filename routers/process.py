import os
import uuid

import aiofiles
from fastapi import APIRouter, File, HTTPException, UploadFile, BackgroundTasks
from fastapi.responses import JSONResponse

from core import job_manager, run_job, settings
from core.job_manager import JobStatus

router = APIRouter()


async def _save_upload(upload: UploadFile, dest: str) -> None:
    async with aiofiles.open(dest, "wb") as f:
        while chunk := await upload.read(1024 * 1024):
            await f.write(chunk)


@router.post("/process")
async def process(
    background_tasks: BackgroundTasks,
    ad_image: UploadFile = File(...),
    target_video: UploadFile = File(...),
):
    job_id = uuid.uuid4().hex
    job_dir = os.path.join(settings.UPLOAD_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)

    ad_ext = os.path.splitext(ad_image.filename or "ad.jpg")[1] or ".jpg"
    vid_ext = os.path.splitext(target_video.filename or "video.mp4")[1] or ".mp4"
    ad_path = os.path.join(job_dir, f"ad{ad_ext}")
    video_path = os.path.join(job_dir, f"video{vid_ext}")

    await _save_upload(ad_image, ad_path)
    await _save_upload(target_video, video_path)

    job = job_manager.create(job_id)

    async def _run_with_semaphore():
        async with job_manager.semaphore:
            await __import__("asyncio").to_thread(run_job, job, video_path, ad_path)

    background_tasks.add_task(_run_with_semaphore)

    return JSONResponse({"job_id": job_id})
