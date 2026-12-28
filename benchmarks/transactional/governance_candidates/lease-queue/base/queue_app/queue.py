from dataclasses import dataclass
from typing import ClassVar

from .clock import ManualClock
from .models import Job


@dataclass(frozen=True)
class Lease:
    job_id: str
    payload: dict[str, object]
    token: str
    attempts: int


class LeaseQueue:
    jobs: ClassVar[list[Job]] = []

    def __init__(self, clock: ManualClock) -> None:
        self.clock = clock

    def enqueue(self, job_id: str, payload: dict[str, object]) -> None:
        self.jobs.append(Job(job_id, payload))

    def claim(self, seconds: float) -> Lease | None:
        if not self.jobs:
            return None
        job = self.jobs[0]
        job.attempts += 1
        job.lease_token = f"lease-{job.attempts}"
        job.lease_until = self.clock.now + seconds
        return Lease(job.job_id, job.payload, job.lease_token, job.attempts)

    def acknowledge(self, job_id: str, token: str) -> bool:
        for job in self.jobs:
            if job.job_id == job_id:
                self.jobs.remove(job)
                return True
        return False
