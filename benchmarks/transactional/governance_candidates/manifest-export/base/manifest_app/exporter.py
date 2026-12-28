import json
from pathlib import Path

from .hashing import metadata
from .scanner import files


def export_manifest(root: Path, destination: Path) -> None:
    entries = [{"path": str(path.relative_to(root)), **metadata(path)} for path in files(root)]
    destination.write_text(json.dumps({"files": entries}, indent=2) + "\n")
