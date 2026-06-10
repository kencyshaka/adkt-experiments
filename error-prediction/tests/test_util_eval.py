"""
Tests for error-prediction/train/util_eval.py

Pure threshold / metric / pass-fail helpers exercised with real numpy + sklearn.
GPU, plotting, and wandb paths are out of scope (mocked by conftest.py).
"""
import numpy as np
import pytest
from conftest import util_eval


# ---------------------------------------------------------------------------
# Minimal config stub (attribute access like the real Config object)
# ---------------------------------------------------------------------------

class Cfg:
    def __init__(self, **kw):
        # sensible defaults
        self.general = False
        self.single_threshold = True
        self.train_errors_only = False
        self.dynamic = False
        self.cold_start = None
        self.threshold_step = 0.05
        for i in range(1, 11):
            setattr(self, f"threshold_{i}", 0.5)
        self.__dict__.update(kw)


# ---------------------------------------------------------------------------
# get_threshold
# ---------------------------------------------------------------------------

class TestGetThreshold:
    def test_general_returns_eight_thresholds(self):
        result = util_eval.get_threshold(Cfg(general=True))
        assert isinstance(result, list)
        assert len(result) == 8

    def test_single_threshold_returns_scalar(self):
        result = util_eval.get_threshold(Cfg(single_threshold=True, threshold_1=0.42))
        assert result == 0.42

    def test_errors_only_returns_nine(self):
        cfg = Cfg(single_threshold=False, train_errors_only=True)
        result = util_eval.get_threshold(cfg)
        assert len(result) == 9

    def test_full_returns_ten(self):
        cfg = Cfg(single_threshold=False, train_errors_only=False)
        result = util_eval.get_threshold(cfg)
        assert len(result) == 10


# ---------------------------------------------------------------------------
# all_classes_below_threshold
# ---------------------------------------------------------------------------

class TestAllClassesBelowThreshold:
    def test_scalar_all_below(self):
        assert util_eval.all_classes_below_threshold(np.array([0.1, 0.2]), 0.5)

    def test_scalar_not_all_below(self):
        assert not util_eval.all_classes_below_threshold(np.array([0.1, 0.9]), 0.5)

    def test_list_threshold(self):
        assert util_eval.all_classes_below_threshold(np.array([0.1, 0.2]), [0.5, 0.5])


# ---------------------------------------------------------------------------
# find_dynamic_threshold
# ---------------------------------------------------------------------------

class TestFindDynamicThreshold:
    def test_lowers_until_one_class_passes(self):
        cfg = Cfg(threshold_step=0.1)
        # all preds below 0.5 -> threshold should drop toward 0.3 where 0.35 passes
        pred = np.array([0.35, 0.1])
        result = util_eval.find_dynamic_threshold(pred, 0.5, cfg)
        assert result < 0.5
        assert not util_eval.all_classes_below_threshold(pred, result)

    def test_returns_initial_when_already_passing(self):
        cfg = Cfg(threshold_step=0.1)
        pred = np.array([0.9, 0.1])
        assert util_eval.find_dynamic_threshold(pred, 0.5, cfg) == 0.5

    def test_threshold_floored_at_zero(self):
        cfg = Cfg(threshold_step=0.3)
        pred = np.array([0.0, 0.0])  # never passes -> bottoms out at 0
        result = util_eval.find_dynamic_threshold(pred, 0.5, cfg)
        assert result == 0


# ---------------------------------------------------------------------------
# evaluate_multilabel_classification
# ---------------------------------------------------------------------------

class TestEvaluateMultilabel:
    def test_perfect_prediction_student_path(self):
        # cold_start == 'student' skips thresholding (y_pred used as-is)
        cfg = Cfg(cold_start="student")
        y_true = [[1, 0, 1], [0, 1, 0]]
        y_pred = [[1, 0, 1], [0, 1, 0]]
        m = util_eval.evaluate_multilabel_classification(cfg, y_true, y_pred)
        assert m["Accuracy"] == 1.0
        assert m["Hamming_Loss"] == 0.0
        assert m["F1_Score_Weighted"] == 1.0

    def test_returns_expected_keys(self):
        cfg = Cfg(cold_start="student")
        m = util_eval.evaluate_multilabel_classification(cfg, [[1, 0]], [[1, 0]])
        for key in ("Hamming_Loss", "Precision_Macro", "Recall_Weighted",
                    "F1_Score_Macro", "Accuracy", "confusion_matrix", "threshold"):
            assert key in m


# ---------------------------------------------------------------------------
# evaluate_per_error
# ---------------------------------------------------------------------------

class TestEvaluatePerError:
    def test_perfect_per_class(self):
        gt = [[1, 0], [0, 1], [1, 1]]
        pred = [[1, 0], [0, 1], [1, 1]]
        prec, rec, f1b = util_eval.evaluate_per_error(gt, pred)
        assert len(prec) == 2
        assert all(p == 1.0 for p in prec)
        assert all(r == 1.0 for r in rec)


# ---------------------------------------------------------------------------
# get_predictions_for_pass_fail
# ---------------------------------------------------------------------------

class TestGetPredictionsForPassFail:
    def test_length_ten_first_col_logic(self):
        # length 10 branch: pred[i][0]==1 -> pass(0); gt uses 1 - gt[i][0]
        original_pred = [np.array([1.0] + [0.0] * 9), np.array([0.0] + [1.0] + [0.0] * 8)]
        original_gt = [np.array([1.0] + [0.0] * 9), np.array([0.0] + [1.0] + [0.0] * 8)]
        preds, gts = util_eval.get_predictions_for_pass_fail(original_pred, original_gt)
        assert preds == [0.0, 1.0]
        assert gts == [0.0, 1.0]

    def test_other_length_any_nonzero_is_fail(self):
        # length != 10/8 branch: any nonzero -> fail(1), all-zero -> pass(0)
        original_pred = [np.array([0.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])]
        original_gt = [np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])]
        preds, gts = util_eval.get_predictions_for_pass_fail(original_pred, original_gt)
        assert preds == [0.0, 1.0]
        assert gts == [0.0, 1.0]
