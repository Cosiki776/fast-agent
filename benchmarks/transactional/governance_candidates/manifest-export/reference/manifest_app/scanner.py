from pathlib import Path


def files(root: Path, excluded: set[Path]) -> list[Path]:
    result: list[Path] = []
    for path in root.rglob("*"):
        if path in excluded:
            continue
        if path.is_symlink():
            raise ValueError(f"symlink is not supported: {path.relative_to(root)}")
        if path.is_file():
            result.append(path)
    return sorted(result, key=lambda path: path.relative_to(root).as_posix())
