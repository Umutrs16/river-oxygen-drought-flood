"""Join tables that were stored in parts for the public repository."""

from __future__ import annotations

from pathlib import Path


def restore(root: Path | None = None) -> list[Path]:
    base = root or Path(__file__).resolve().parents[1]
    written = []
    for folder in (base / "data" / "processed", base / "data" / "interim"):
        if not folder.exists():
            continue
        groups: dict[str, list[Path]] = {}
        for part in folder.glob("*.part*"):
            groups.setdefault(part.name.split(".part")[0], []).append(part)
        for name, parts in groups.items():
            target = folder / name
            if target.exists():
                continue
            with target.open("wb") as handle:
                for part in sorted(parts):
                    handle.write(part.read_bytes())
            written.append(target)
    return written


if __name__ == "__main__":
    for path in restore():
        print(path)
