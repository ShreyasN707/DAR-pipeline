import asyncio

from fastapi import APIRouter, HTTPException
from sse_starlette.sse import EventSourceResponse

from core import job_manager
from core.job_manager import JobStatus

router = APIRouter()

POLL_INTERVAL = 0.25
MAX_WAIT_SECONDS = 3600


@router.get("/stream/{job_id}")
async def stream(job_id: str):
    job = job_manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")

    async def event_generator():
        elapsed = 0.0
        while elapsed < MAX_WAIT_SECONDS:
            try:
                message = job.queue.get_nowait()
                yield {"data": message}
                if job.status in (JobStatus.DONE, JobStatus.ERROR):
                    break
            except asyncio.QueueEmpty:
                if job.status in (JobStatus.DONE, JobStatus.ERROR) and job.queue.empty():
                    break
                await asyncio.sleep(POLL_INTERVAL)
                elapsed += POLL_INTERVAL

    return EventSourceResponse(event_generator())
