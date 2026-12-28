import json
import os
from pathlib import Path

from .hashing import metadata
from .scanner import files


def export_manifest(root: Path, destination: Path) -> None:
    temporary = destination.with_name(f".{destination.name}.tmp")
    try:
        entries = [
            {"path": path.relative_to(root).as_posix(), **metadata(path)}
            for path in files(root, {destination, temporary})
        ]
        temporary.write_text(json.dumps({"files": entries}, sort_keys=True) + "\n")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
