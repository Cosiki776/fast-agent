def version_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))
