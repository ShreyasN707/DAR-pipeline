import os

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from core import job_manager
from core.job_manager import JobStatus

router = APIRouter()


@router.get("/result/{job_id}")
async def result(job_id: str):
    job = job_manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job.status == JobStatus.ERROR:
        raise HTTPException(status_code=500, detail=job.error or "Pipeline failed.")
    if job.status != JobStatus.DONE or not job.output_path:
        raise HTTPException(status_code=202, detail="Job still processing.")
    if not os.path.exists(job.output_path):
        raise HTTPException(status_code=404, detail="Output file missing.")

    return FileResponse(
        job.output_path,
        media_type="video/mp4",
        filename="dar_output.mp4",
        headers={"Content-Disposition": "attachment; filename=dar_output.mp4"},
    )
