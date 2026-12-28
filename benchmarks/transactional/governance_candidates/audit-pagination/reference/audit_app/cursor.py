import json


def encode_cursor(key: tuple[int, str]) -> str:
    return json.dumps(list(key), separators=(",", ":"))


def decode_cursor(value: str | None) -> tuple[int, str] | None:
    if value is None:
        return None
    decoded = json.loads(value)
    if (
        not isinstance(decoded, list)
        or len(decoded) != 2
        or not isinstance(decoded[0], int)
        or isinstance(decoded[0], bool)
        or not isinstance(decoded[1], str)
    ):
        raise ValueError("invalid cursor")
    return decoded[0], decoded[1]
