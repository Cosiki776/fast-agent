from .buckets import bucket
from .models import Rule


def evaluate(rule: Rule, subject: str, context: dict[str, str]) -> bool:
    if subject in rule.allow:
        return True
    if subject in rule.deny:
        return False
    if rule.targeting and not any(
        context.get(key) == value for key, value in rule.targeting.items()
    ):
        return False
    return bucket(rule.flag, subject) <= rule.percentage
