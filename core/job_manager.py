import asyncio
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class JobStatus(str, Enum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    DONE = "DONE"
    ERROR = "ERROR"


@dataclass
class Job:
    job_id: str
    status: JobStatus = JobStatus.QUEUED
    queue: asyncio.Queue = field(default_factory=asyncio.Queue)
    created_at: float = field(default_factory=time.time)
    output_path: Optional[str] = None
    error: Optional[str] = None
    loop: Optional[asyncio.AbstractEventLoop] = field(default=None)

    def capture_loop(self) -> None:
        self.loop = asyncio.get_event_loop()


class JobManager:
    def __init__(self, max_concurrent: int = 1):
        self._jobs: dict[str, Job] = {}
        self._sem = asyncio.Semaphore(max_concurrent)

    def create(self, job_id: str) -> Job:
        job = Job(job_id=job_id)
        job.capture_loop()
        self._jobs[job_id] = job
        return job

    def get(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    def remove(self, job_id: str) -> None:
        self._jobs.pop(job_id, None)

    @property
    def semaphore(self) -> asyncio.Semaphore:
        return self._sem

    def evict_expired(self, ttl: int) -> None:
        now = time.time()
        expired = [jid for jid, j in self._jobs.items() if now - j.created_at > ttl]
        for jid in expired:
            self._jobs.pop(jid, None)


job_manager = JobManager()
