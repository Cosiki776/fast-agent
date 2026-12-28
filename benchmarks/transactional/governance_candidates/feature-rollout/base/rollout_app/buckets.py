def bucket(flag: str, subject: str) -> int:
    return hash((flag, subject)) % 100
