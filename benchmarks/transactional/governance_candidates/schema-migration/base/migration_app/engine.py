from .errors import FutureVersionError
from .steps import v1_to_v2, v2_to_v3

CURRENT_VERSION = 3


def migrate(document: dict[str, object]) -> dict[str, object]:
    version = int(document.get("version", 1))
    if version > CURRENT_VERSION:
        raise FutureVersionError(version)
    if version == 1:
        return v1_to_v2(document)
    if version == 2:
        return v2_to_v3(document)
    return document
