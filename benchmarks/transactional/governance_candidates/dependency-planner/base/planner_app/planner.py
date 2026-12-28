from .errors import CycleError, UnknownDependency
from .models import Step


def build_plan(steps: list[Step]) -> list[str]:
    by_name = {step.name: step for step in steps}
    for step in steps:
        for dependency in step.dependencies:
            if dependency not in by_name:
                raise UnknownDependency(dependency)
    remaining = [step for step in steps if step.enabled]
    result: list[str] = []
    while remaining:
        ready = [step for step in remaining if not step.dependencies]
        if not ready:
            raise CycleError(tuple(step.name for step in remaining))
        current = ready[-1]
        result.append(current.name)
        remaining = [
            Step(step.name, tuple(d for d in step.dependencies if d != current.name), step.enabled)
            for step in remaining
            if step.name != current.name
        ]
    return result
