import hashlib


def bucket(flag: str, subject: str) -> int:
    digest = hashlib.sha256(f"{flag}\0{subject}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % 100
