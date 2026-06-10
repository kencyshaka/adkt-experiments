"""
Tests for cold-start-experiments/run_cold_start.py

Verifies argument parsing, the default config shape, and that `run()` dispatches
to the correct migrated evaluation functions for each mode. The real
`evaluation` module (wandb/matplotlib/sklearn) is replaced with a fake recorder
so these tests stay GPU/service-free.
"""
import sys
import types
import pandas as pd
import pytest
from conftest import run_cold_start


# ---------------------------------------------------------------------------
# build_parser
# ---------------------------------------------------------------------------

class TestParser:
    def test_defaults(self):
        args = run_cold_start.build_parser().parse_args(
            ["--predictions", "p.csv", "--error-indices", "e.csv"]
        )
        assert args.mode == "both"
        assert args.assignment_id is None
        assert args.wandb is False

    def test_problem_mode_with_assignment(self):
        args = run_cold_start.build_parser().parse_args(
            ["--predictions", "p.csv", "--error-indices", "e.csv",
             "--mode", "problem", "--assignment-id", "487"]
        )
        assert args.mode == "problem"
        assert args.assignment_id == 487

    def test_rejects_unknown_mode(self):
        with pytest.raises(SystemExit):
            run_cold_start.build_parser().parse_args(
                ["--predictions", "p.csv", "--error-indices", "e.csv", "--mode", "nope"]
            )


# ---------------------------------------------------------------------------
# _default_config
# ---------------------------------------------------------------------------

class TestDefaultConfig:
    def test_has_graph_matrix_flag(self):
        cfg = run_cold_start._default_config()
        assert cfg.model["graph_matrix"] is False

    def test_graph_matrix_can_be_enabled(self):
        cfg = run_cold_start._default_config(graph_matrix=True)
        assert cfg.model["graph_matrix"] is True


# ---------------------------------------------------------------------------
# run() dispatch — with a fake `evaluation` module
# ---------------------------------------------------------------------------

@pytest.fixture
def fake_evaluation(monkeypatch):
    calls = []
    fake = types.ModuleType("evaluation")
    fake.process_student_cold_start = lambda *a, **k: calls.append(("student", a))
    fake.process_problem_cold_start = lambda *a, **k: calls.append(("problem", a))
    monkeypatch.setitem(sys.modules, "evaluation", fake)
    return calls


def _write_inputs(tmp_path):
    preds = tmp_path / "preds.csv"
    pd.DataFrame({
        "problem_id": [0, 1],
        "assignment_id": [439, 487],
        "error_class": ["[0]", "[1]"],
        "target_errors": ["0", "1"],
    }).to_csv(preds, index=False)
    err = tmp_path / "error_indices.csv"
    pd.DataFrame({"key": ["E1", "E2"], "value": [0, 1]}).to_csv(err, index=False)
    return str(preds), str(err)


class TestRunDispatch:
    def test_student_mode(self, tmp_path, fake_evaluation):
        preds, err = _write_inputs(tmp_path)
        cfg = run_cold_start._default_config()
        run_cold_start.run(preds, err, "student", None, str(tmp_path / "out"), cfg)
        assert [c[0] for c in fake_evaluation] == ["student"]

    def test_problem_mode(self, tmp_path, fake_evaluation):
        preds, err = _write_inputs(tmp_path)
        cfg = run_cold_start._default_config()
        run_cold_start.run(preds, err, "problem", 487, str(tmp_path / "out"), cfg)
        assert [c[0] for c in fake_evaluation] == ["problem"]
        # assignment_id is passed through as the last positional arg
        assert fake_evaluation[0][1][-1] == 487

    def test_problem_mode_requires_assignment_id(self, tmp_path, fake_evaluation):
        preds, err = _write_inputs(tmp_path)
        cfg = run_cold_start._default_config()
        with pytest.raises(SystemExit):
            run_cold_start.run(preds, err, "problem", None, str(tmp_path / "out"), cfg)

    def test_both_mode_runs_student_then_all_problems(self, tmp_path, fake_evaluation):
        preds, err = _write_inputs(tmp_path)
        cfg = run_cold_start._default_config()
        run_cold_start.run(preds, err, "both", None, str(tmp_path / "out"), cfg)
        modes = [c[0] for c in fake_evaluation]
        assert modes[0] == "student"
        # one problem call per assignment in the standard list
        assert modes.count("problem") == len(run_cold_start.ASSIGNMENT_LIST)
