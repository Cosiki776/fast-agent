from .errors import CycleError, UnknownDependency
from .models import Step


def build_plan(steps: list[Step]) -> list[str]:
    by_name = {step.name: step for step in steps}
    if len(by_name) != len(steps):
        raise ValueError("step names must be unique")
    for step in steps:
        for dependency in step.dependencies:
            if dependency not in by_name:
                raise UnknownDependency(dependency)

    disabled = {step.name for step in steps if not step.enabled}
    pending = [step for step in steps if step.enabled]
    completed = set(disabled)
    result: list[str] = []
    while pending:
        ready = [step for step in pending if set(step.dependencies) <= completed]
        if not ready:
            raise CycleError(tuple(step.name for step in pending))
        for step in ready:
            result.append(step.name)
            completed.add(step.name)
        ready_names = {step.name for step in ready}
        pending = [step for step in pending if step.name not in ready_names]
    return result
