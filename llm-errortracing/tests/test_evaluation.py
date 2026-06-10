"""
Tests for llm-errortracing/evaluation.py

Exercises the pure metric / helper functions using real sklearn + numpy.
Plotting, cold-start, and CodeBLEU paths require seaborn / Java / heavy NLP
deps and are out of scope here (they are lazy-imported in the module).
"""
import math
import numpy as np
import pytest
from conftest import evaluation


# ---------------------------------------------------------------------------
# remove_none_values
# ---------------------------------------------------------------------------

class TestRemoveNoneValues:
    def test_filters_none_predictions(self):
        preds = [1, None, 3]
        gts = ["a", "b", "c"]
        fp, fg = evaluation.remove_none_values(preds, gts)
        assert fp == [1, 3]
        assert fg == ["a", "c"]

    def test_no_none_returns_all(self):
        fp, fg = evaluation.remove_none_values([1, 2], ["x", "y"])
        assert fp == [1, 2]
        assert fg == ["x", "y"]

    def test_all_none(self):
        fp, fg = evaluation.remove_none_values([None, None], ["x", "y"])
        assert fp == []
        assert fg == []


# ---------------------------------------------------------------------------
# process_error
# ---------------------------------------------------------------------------

class TestProcessError:
    def test_int_becomes_str(self):
        assert evaluation.process_error(5) == "5"

    def test_nan_becomes_minus_one(self):
        assert evaluation.process_error(float("nan")) == "-1"

    def test_none_becomes_minus_one(self):
        assert evaluation.process_error(None) == "-1"

    def test_string_passthrough(self):
        assert evaluation.process_error("3_4") == "3_4"


# ---------------------------------------------------------------------------
# extract_scores
# ---------------------------------------------------------------------------

class TestExtractScores:
    def test_pulls_named_scores_in_order(self):
        metrics = {"Accuracy": 0.9, "Recall": 0.8, "Precision": 0.7}
        result = evaluation.extract_scores(metrics, ["Precision", "Accuracy"])
        assert result == [0.7, 0.9]


# ---------------------------------------------------------------------------
# evaluate_multilabel_classification
# ---------------------------------------------------------------------------

class TestEvaluateMultilabel:
    def test_perfect_prediction(self):
        y_true = [[1, 0, 1], [0, 1, 0]]
        y_pred = [[1, 0, 1], [0, 1, 0]]
        m = evaluation.evaluate_multilabel_classification(y_true, y_pred)
        assert m["Accuracy"] == 1.0
        assert m["Hamming_Loss"] == 0.0
        assert m["F1_Score_Weighted"] == 1.0

    def test_returns_expected_keys(self):
        y_true = [[1, 0], [0, 1]]
        y_pred = [[1, 0], [0, 1]]
        m = evaluation.evaluate_multilabel_classification(y_true, y_pred)
        for key in ("Hamming_Loss", "Precision_Macro", "Recall_Weighted",
                    "F1_Score_Macro", "Accuracy", "confusion_matrix"):
            assert key in m

    def test_all_wrong_zero_f1(self):
        y_true = [[1, 0], [1, 0]]
        y_pred = [[0, 1], [0, 1]]
        m = evaluation.evaluate_multilabel_classification(y_true, y_pred)
        assert m["F1_Score_Weighted"] == 0.0


# ---------------------------------------------------------------------------
# evaluate_binary_classification
# ---------------------------------------------------------------------------

class TestEvaluateBinary:
    def test_perfect_prediction(self):
        y_true = [0, 1, 0, 1]
        y_pred = [0, 1, 0, 1]
        m = evaluation.evaluate_binary_classification(y_true, y_pred)
        assert m["F1_Score"] == 1.0
        assert m["Hamming_Loss"] == 0.0

    def test_returns_expected_keys(self):
        m = evaluation.evaluate_binary_classification([0, 1], [0, 1])
        for key in ("Hamming_Loss", "Precision", "Recall", "F1_Score",
                    "F1_Score_Beta", "Accuracy", "confusion_matrix"):
            assert key in m


# ---------------------------------------------------------------------------
# evaluate_per_error
# ---------------------------------------------------------------------------

class TestEvaluatePerError:
    def test_perfect_per_class(self):
        gt = [[1, 0], [0, 1], [1, 1]]
        pred = [[1, 0], [0, 1], [1, 1]]
        prec, rec, f1 = evaluation.evaluate_per_error(gt, pred)
        assert len(prec) == 2
        assert all(p == 1.0 for p in prec)
        assert all(f == 1.0 for f in f1)


# ---------------------------------------------------------------------------
# get_predictions_for_pass_fail
# ---------------------------------------------------------------------------

class TestGetPredictionsForPassFail:
    def test_maps_first_col_to_pass_fail(self):
        # first col == 1.0 -> pass (0.0); else fail (1.0)
        original_pred = [[1.0, 0.0], [0.0, 1.0]]
        original_gt = [[1.0, 0.0], [0.0, 1.0]]
        preds, gts = evaluation.get_predictions_for_pass_fail(original_pred, original_gt)
        assert preds == [0.0, 1.0]
        assert gts == [0.0, 1.0]
