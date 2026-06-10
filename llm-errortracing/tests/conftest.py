"""
pytest conftest — stubs heavy deps and loads hyphenated packages by file path.

All test files in this directory can do:
    from conftest import model, data_loader
or import them directly since conftest runs first and patches sys.modules.
"""
import sys
import os
import importlib.util
from unittest.mock import MagicMock

# Stub heavy dependencies before any project module is loaded.
# (sklearn and numpy are installed for real so compute_metrics is genuinely tested.)
_STUBS = ["torch", "wandb", "transformers", "unsloth", "trl", "peft", "datasets",
          "accelerate", "tqdm", "huggingface_hub"]
for _mod in _STUBS:
    if _mod not in sys.modules:
        sys.modules[_mod] = MagicMock()

# Sub-modules imported via `from x.y import z` must be registered in sys.modules
for _submod in ["transformers.utils", "trl.core", "torch.nn",
                "torch.nn.functional", "torch.utils", "torch.utils.data",
                "peft.utils", "peft.utils.other"]:
    if _submod not in sys.modules:
        sys.modules[_submod] = MagicMock()

# scipy/sklearn run issubclass(x, torch.Tensor); a MagicMock breaks that, so
# torch.Tensor must be a real class.
sys.modules["torch"].Tensor = type("Tensor", (), {})

ADKT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PKG = os.path.join(ADKT, "llm-errortracing")

if ADKT not in sys.path:
    sys.path.insert(0, ADKT)


def _load(filename):
    """Load a module from the llm-errortracing package by filename."""
    path = os.path.join(PKG, filename)
    name = filename.replace(".py", "").replace("-", "_")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Pre-load the modules tests need; tests can import from conftest
model = _load("model.py")
data_loader = _load("data_loader.py")
train = _load("train.py")
evaluation = _load("evaluation.py")
main = _load("main.py")
data_processor = _load("data_processor.py")
dkt_main = _load("dkt_main.py")
