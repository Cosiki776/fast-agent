from copy import deepcopy
from dataclasses import dataclass

from .clock import ManualClock
from .models import Job


@dataclass(frozen=True)
class Lease:
    job_id: str
    payload: dict[str, object]
    token: str
    attempts: int


class LeaseQueue:
    def __init__(self, clock: ManualClock) -> None:
        self.clock = clock
        self.jobs: list[Job] = []

    def enqueue(self, job_id: str, payload: dict[str, object]) -> None:
        self.jobs.append(Job(job_id, deepcopy(payload)))

    def claim(self, seconds: float) -> Lease | None:
        for job in self.jobs:
            if job.lease_token is not None and job.lease_until > self.clock.now:
                continue
            job.attempts += 1
            job.lease_token = f"{job.job_id}-lease-{job.attempts}"
            job.lease_until = self.clock.now + seconds
            return Lease(job.job_id, deepcopy(job.payload), job.lease_token, job.attempts)
        return None

    def acknowledge(self, job_id: str, token: str) -> bool:
        for job in self.jobs:
            if job.job_id == job_id and job.lease_token == token:
                self.jobs.remove(job)
                return True
        return False
