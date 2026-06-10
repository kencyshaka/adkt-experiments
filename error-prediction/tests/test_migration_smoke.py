"""
Smoke tests for the error-prediction migration.

These don't run training (no GPU / torch here). They verify that:
  * the src.config / src.ProgSnap2 subpackage imports work after migration, and
  * every migrated .py file is syntactically valid (compiles).
"""
import os
import py_compile
import glob
import pytest

EP_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def test_config_imports():
    from src.config import Config
    cfg = Config()
    # a few stable attributes that should always exist
    assert hasattr(cfg, "model_type")
    assert hasattr(cfg, "assignment_list")
    assert isinstance(cfg.assignment_list, list)


def test_progsnap_imports():
    from src.ProgSnap2 import ProgSnap2Dataset  # noqa: F401


# Scratch/experimental files that are already broken in the upstream repo
# (pre-existing syntax errors, not introduced by the migration).
_KNOWN_BROKEN = {"train/x2.py"}


def _all_py_files():
    files = []
    for sub in ("train", "prepare", "src"):
        files.extend(glob.glob(os.path.join(EP_ROOT, sub, "*.py")))
    return sorted(files)


@pytest.mark.parametrize("path", _all_py_files(), ids=lambda p: os.path.relpath(p, EP_ROOT))
def test_file_compiles(path):
    """Every migrated source file must be syntactically valid (compiles)."""
    rel = os.path.relpath(path, EP_ROOT)
    if rel in _KNOWN_BROKEN:
        pytest.xfail(f"{rel} has a pre-existing syntax error in the upstream repo")
    py_compile.compile(path, doraise=True)
