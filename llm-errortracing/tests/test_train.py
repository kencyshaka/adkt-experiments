"""
Tests for llm-errortracing/train.py

Only the pure, GPU-free helpers are exercised: compute_metrics (real sklearn),
collator, print_number_of_trainable_model_parameters, and get_peft_config
(verifying target-module selection via the mocked LoraConfig). Trainers
themselves require a GPU + real transformers/trl and are out of scope here.
"""
import numpy as np
import pytest
from conftest import train


# ---------------------------------------------------------------------------
# compute_metrics — uses real sklearn.f1_score
# ---------------------------------------------------------------------------

class TestComputeMetrics:
    def test_perfect_prediction_gives_f1_one(self):
        labels = np.array([[1, 0, 1], [0, 1, 0]])
        # predictions > 0 must reproduce the labels exactly
        predictions = np.array([[1.0, -1.0, 1.0], [-1.0, 1.0, -1.0]])
        result = train.compute_metrics((predictions, labels))
        assert result["f1_micro"] == 1.0
        assert result["f1_macro"] == 1.0
        assert result["f1_weighted"] == 1.0

    def test_returns_all_three_keys(self):
        labels = np.array([[1, 0], [0, 1]])
        predictions = np.array([[0.5, -0.5], [-0.5, 0.5]])
        result = train.compute_metrics((predictions, labels))
        assert set(result.keys()) == {"f1_micro", "f1_macro", "f1_weighted"}

    def test_threshold_at_zero(self):
        # Only values strictly > 0 count as positive
        labels = np.array([[1, 0]])
        predictions = np.array([[0.01, 0.0]])
        result = train.compute_metrics((predictions, labels))
        assert result["f1_micro"] == 1.0


# ---------------------------------------------------------------------------
# collator
# ---------------------------------------------------------------------------

class TestCollator:
    def test_groups_keys_into_lists(self):
        batch = [
            {"input_ids": [1, 2], "query": "a"},
            {"input_ids": [3, 4], "query": "b"},
        ]
        result = train.collator(batch)
        assert result["input_ids"] == [[1, 2], [3, 4]]
        assert result["query"] == ["a", "b"]

    def test_single_element_batch(self):
        result = train.collator([{"x": 1, "y": 2}])
        assert result == {"x": [1], "y": [2]}


# ---------------------------------------------------------------------------
# print_number_of_trainable_model_parameters
# ---------------------------------------------------------------------------

class _FakeParam:
    def __init__(self, n, requires_grad):
        self._n = n
        self.requires_grad = requires_grad

    def numel(self):
        return self._n


class _FakeModel:
    def __init__(self, params):
        self._params = params

    def named_parameters(self):
        for i, p in enumerate(self._params):
            yield f"param_{i}", p


class TestPrintTrainableParams:
    def test_reports_counts_and_percentage(self):
        model = _FakeModel([
            _FakeParam(100, True),
            _FakeParam(100, False),
        ])
        out = train.print_number_of_trainable_model_parameters(model)
        assert "trainable model parameters: 100" in out
        assert "all model parameters: 200" in out
        assert "50.00%" in out

    def test_all_trainable_is_100_percent(self):
        model = _FakeModel([_FakeParam(50, True), _FakeParam(50, True)])
        out = train.print_number_of_trainable_model_parameters(model)
        assert "100.00%" in out


# ---------------------------------------------------------------------------
# get_peft_config — verify target-module / task-type selection
# ---------------------------------------------------------------------------

class _Cfg:
    """Minimal Munch-like config object."""
    def __init__(self, name, with_multi=False):
        self.model = {"name": name, "with_Multi": with_multi}


class TestGetPeftConfig:
    def test_codet5_uses_seq2seq_targets(self):
        # LoraConfig is mocked; assert it was called with the codet5 modules
        cfg = _Cfg("codet5-base")
        train.get_peft_config(cfg)
        _, kwargs = train.LoraConfig.call_args
        assert "qkv_proj" in kwargs["target_modules"]

    def test_multilabel_uses_causal_targets_seq_cls(self):
        cfg = _Cfg("llama3", with_multi=True)
        train.get_peft_config(cfg)
        _, kwargs = train.LoraConfig.call_args
        assert "q_proj" in kwargs["target_modules"]

    def test_default_causal_lm(self):
        cfg = _Cfg("llama3", with_multi=False)
        train.get_peft_config(cfg)
        _, kwargs = train.LoraConfig.call_args
        assert kwargs["task_type"] == "CAUSAL_LM"
        assert "gate_proj" in kwargs["target_modules"]
