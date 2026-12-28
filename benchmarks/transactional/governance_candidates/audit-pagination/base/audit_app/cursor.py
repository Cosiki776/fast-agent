def encode_cursor(offset: int) -> str:
    return str(offset)


def decode_cursor(value: str | None) -> int:
    return int(value or 0)
