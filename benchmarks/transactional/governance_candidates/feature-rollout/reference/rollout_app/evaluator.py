from .buckets import bucket
from .models import Rule


def evaluate(rule: Rule, subject: str, context: dict[str, str]) -> bool:
    if subject in rule.deny:
        return False
    if subject in rule.allow:
        return True
    if any(context.get(key) != value for key, value in rule.targeting.items()):
        return False
    if rule.percentage <= 0:
        return False
    if rule.percentage >= 100:
        return True
    return bucket(rule.flag, subject) < rule.percentage
