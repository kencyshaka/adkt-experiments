"""
pytest conftest for cold-start-experiments.

Loads the (hyphenated-package) module by file path. matplotlib is forced to the
non-interactive Agg backend so plotting helpers never try to open a display.
"""
import sys
import os
import importlib.util

import matplotlib
matplotlib.use("Agg")

PKG = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PKG not in sys.path:
    sys.path.insert(0, PKG)


def _load(filename):
    path = os.path.join(PKG, filename)
    name = filename.replace(".py", "").replace("-", "_")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


eda = _load("eda_student_cold_start.py")
run_cold_start = _load("run_cold_start.py")
