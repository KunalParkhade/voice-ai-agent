from pathlib import Path

import pytest

from src.safety import UnsafePathError, safe_path


def test_safe_path_allows_output_subpath(tmp_path: Path):
    base = tmp_path / "output"
    target = safe_path(base, "sub/file.py")
    assert str(target).startswith(str(base.resolve()))


def test_safe_path_blocks_traversal(tmp_path: Path):
    base = tmp_path / "output"
    with pytest.raises(UnsafePathError):
        safe_path(base, "../hack.txt")
