from dataclasses import dataclass


@dataclass
class Job:
    job_id: str
    payload: dict[str, object]
    attempts: int = 0
    lease_token: str | None = None
    lease_until: float = 0.0
