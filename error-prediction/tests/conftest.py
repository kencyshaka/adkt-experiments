"""
pytest conftest for the error-prediction package.

Stubs heavy/unavailable deps (torch, wandb, seaborn, tqdm, ...) and loads the
train/ modules by file path so the pure helpers can be tested without a GPU.
numpy, pandas, scikit-learn and matplotlib are used for real where installed.
"""
import sys
import os
import importlib.util
from unittest.mock import MagicMock

_STUBS = ["torch", "wandb", "seaborn", "tqdm", "cbloss", "cbloss.loss"]
for _mod in _STUBS:
    if _mod not in sys.modules:
        sys.modules[_mod] = MagicMock()

# scipy/sklearn run issubclass(x, torch.Tensor); a MagicMock breaks that.
sys.modules["torch"].Tensor = type("Tensor", (), {})
for _submod in ["torch.nn", "torch.nn.functional", "torch.optim", "torch.onnx"]:
    if _submod not in sys.modules:
        sys.modules[_submod] = MagicMock()

EP_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TRAIN = os.path.join(EP_ROOT, "train")
for _p in (EP_ROOT, TRAIN):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load(rel_path):
    """Load a module from the error-prediction package by relative path."""
    path = os.path.join(EP_ROOT, rel_path)
    name = os.path.basename(rel_path).replace(".py", "")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


util_eval = _load("train/util_eval.py")
