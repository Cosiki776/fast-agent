from copy import deepcopy

from .errors import FutureVersionError
from .steps import v1_to_v2, v2_to_v3

CURRENT_VERSION = 3
_STEPS = {1: v1_to_v2, 2: v2_to_v3}


def migrate(document: dict[str, object]) -> dict[str, object]:
    migrated = deepcopy(document)
    version = int(migrated.get("version", 1))
    if version > CURRENT_VERSION:
        raise FutureVersionError(version)
    while version < CURRENT_VERSION:
        migrated = _STEPS[version](migrated)
        version = int(migrated["version"])
    return migrated
