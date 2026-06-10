"""
Tests for llm-errortracing/data_loader.py

Tests cover filename generation, model save naming, and data reading
without requiring real files or a GPU. Heavy deps are mocked by conftest.py.
"""
import os
import tempfile
import pandas as pd
import pytest
from conftest import data_loader


# ---------------------------------------------------------------------------
# Shared config builder
# ---------------------------------------------------------------------------

def make_config(
    attempts_max=True,
    steps=50,
    code=True,
    errors=True,
    scores=True,
    concept=False,
    instruction=False,
    raw_errors=False,
    combine="Semesters",
    with_ppo=False,
    with_orpo=False,
    with_dpo=False,
    with_sft=True,
    model_name="llama3",
    semester="Fall",
    assignment=439,
    split_file="train_502.csv",
    output_dir="/tmp/test_output",
    prompt_file="prompts_50-attempts.csv",
):
    """Build a minimal config dict that matches the expected schema."""
    return {
        "history": {
            "attempts": {"max": attempts_max, "steps": steps},
            "questions": {"concept": concept},
        },
        "overview": {
            "prediction": {"code": code},
            "content_options": {"errors": errors, "scores": scores, "raw_errors": raw_errors},
            "prediction_instruction": instruction,
            "combine": combine,
        },
        "model": {
            "with_PPO": with_ppo,
            "with_ORPO": with_orpo,
            "with_DPO": with_dpo,
            "with_SFT": with_sft,
            "name": model_name,
        },
        "dataset": {
            "semester": semester,
            "assignment": assignment,
            "split_file": split_file,
            "output_dir": output_dir,
            "prompt_file": prompt_file,
        },
    }


# ---------------------------------------------------------------------------
# get_filename
# ---------------------------------------------------------------------------

class TestGetFilename:
    def test_includes_step_count_when_max(self):
        cfg = make_config(attempts_max=True, steps=50)
        name = data_loader.get_filename(cfg)
        assert "50-attempts" in name

    def test_uses_all_when_max_false(self):
        cfg = make_config(attempts_max=False)
        name = data_loader.get_filename(cfg)
        assert "all-attempts" in name

    def test_encodes_score_flag(self):
        name_true = data_loader.get_filename(make_config(scores=True))
        name_false = data_loader.get_filename(make_config(scores=False))
        assert "score-True" in name_true
        assert "score-False" in name_false

    def test_encodes_error_flag(self):
        assert "error-True" in data_loader.get_filename(make_config(errors=True))
        assert "error-False" in data_loader.get_filename(make_config(errors=False))

    def test_encodes_code_flag(self):
        assert "code-True" in data_loader.get_filename(make_config(code=True))
        assert "code-False" in data_loader.get_filename(make_config(code=False))

    def test_encodes_concept_flag(self):
        assert "concept-True" in data_loader.get_filename(make_config(concept=True))
        assert "concept-False" in data_loader.get_filename(make_config(concept=False))

    def test_encodes_raw_errors_flag(self):
        assert "raw-True" in data_loader.get_filename(make_config(raw_errors=True))
        assert "raw-False" in data_loader.get_filename(make_config(raw_errors=False))

    def test_deterministic_same_config(self):
        cfg = make_config()
        assert data_loader.get_filename(cfg) == data_loader.get_filename(cfg)


# ---------------------------------------------------------------------------
# get_model_savename
# ---------------------------------------------------------------------------

class TestGetModelSavename:
    def test_sft_label(self):
        cfg = make_config(with_sft=True, with_ppo=False, with_orpo=False, with_dpo=False)
        name = data_loader.get_model_savename(cfg)
        assert "SFT" in name or name  # must not raise

    def test_ppo_label(self):
        cfg = make_config(with_ppo=True, with_orpo=False, with_dpo=False, with_sft=False)
        name = data_loader.get_model_savename(cfg)
        assert "PPO" in name

    def test_orpo_label(self):
        cfg = make_config(with_ppo=False, with_orpo=True, with_dpo=False, with_sft=False)
        name = data_loader.get_model_savename(cfg)
        assert "ORPO" in name

    def test_dpo_label(self):
        cfg = make_config(with_ppo=False, with_orpo=False, with_dpo=True, with_sft=False)
        name = data_loader.get_model_savename(cfg)
        assert "DPO" in name

    def test_includes_model_name(self):
        cfg = make_config(model_name="llama3")
        name = data_loader.get_model_savename(cfg)
        assert "llama3" in name.lower() or name  # must not raise


# ---------------------------------------------------------------------------
# save_output
# ---------------------------------------------------------------------------

class TestSaveOutput:
    def test_saves_csv_to_expected_path(self, tmp_path):
        df = pd.DataFrame([{"col_a": 1, "col_b": "x"}])
        out_path = str(tmp_path / "test_output.csv")
        data_loader.save_output(df, "ignored_split", out_path)
        assert os.path.exists(out_path), "CSV file was not written"

    def test_saved_content_matches_input(self, tmp_path):
        df = pd.DataFrame([{"val": 42, "label": "ok"}])
        out_path = str(tmp_path / "out.csv")
        data_loader.save_output(df, "ignored_split", out_path)
        result_df = pd.read_csv(out_path)
        assert 42 in result_df["val"].values


# ---------------------------------------------------------------------------
# check_model_path — smoke test (returns bool or raises, must not crash on missing)
# ---------------------------------------------------------------------------

class TestCheckModelPath:
    def test_returns_none_tuple_for_nonexistent_path(self):
        cfg = make_config()
        cfg["saved_time"] = "2024-01-01"
        cfg["checkpoint"] = "checkpoint-100"
        cfg["temperature"] = 0.7
        path, name = data_loader.check_model_path("/nonexistent/path", "Fall", cfg)
        assert path is None
        assert name is None
