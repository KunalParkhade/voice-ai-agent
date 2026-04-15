from __future__ import annotations

from pathlib import Path


class UnsafePathError(ValueError):
    pass


def ensure_output_dir(base_dir: Path) -> Path:
    base = base_dir.resolve()
    base.mkdir(parents=True, exist_ok=True)
    return base


def safe_path(base_dir: Path, requested_name: str) -> Path:
    if not requested_name.strip():
        raise UnsafePathError("Empty filename is not allowed")

    base = ensure_output_dir(base_dir)
    candidate = (base / requested_name).resolve()

    if not str(candidate).startswith(str(base)):
        raise UnsafePathError("Unsafe path detected; only output/ is allowed")

    return candidate
