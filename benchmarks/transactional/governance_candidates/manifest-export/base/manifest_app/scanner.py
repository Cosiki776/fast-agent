from pathlib import Path


def files(root: Path) -> list[Path]:
    return [path for path in root.rglob("*") if path.is_file()]
