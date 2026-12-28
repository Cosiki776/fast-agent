"""Explicit user intent to replace and retry a blocked Run's verification command."""

from __future__ import annotations


def parse_verification_retry(text: str) -> str | None:
    parts = text.strip().split(maxsplit=1)
    if not parts or parts[0] != "/tx-verify":
        return None
    if len(parts) != 2 or not parts[1].strip():
        raise ValueError("Usage: /tx-verify <verification command>")
    return parts[1]
