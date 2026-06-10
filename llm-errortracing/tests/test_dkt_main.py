"""
Tests for llm-errortracing/dkt_main.py

Only the pure text helper `modify_prediction_text_to_error` is unit-tested; the
two-step prediction functions require a trained model + tokenizer.
"""
import pytest
from conftest import dkt_main


class TestModifyPredictionTextToError:
    def test_removes_no_error_option(self):
        text = "- 0: No error (If predicted, no other errors should be listed)\nrest"
        result = dkt_main.modify_prediction_text_to_error(text)
        assert "No error (If predicted" not in result

    def test_removes_zero_if_no_errors_phrase(self):
        text = "Predict [0] (if no errors) or a subset"
        result = dkt_main.modify_prediction_text_to_error(text)
        assert "[0] (if no errors) or " not in result

    def test_rewrites_zero_subset_phrase(self):
        text = "0 or a subset of errors"
        result = dkt_main.modify_prediction_text_to_error(text)
        assert "a subset of errors" in result
        assert not result.startswith("0 or a subset of ")

    def test_changes_range_to_exclude_zero(self):
        text = "choose from 0-9"
        result = dkt_main.modify_prediction_text_to_error(text)
        assert "1-9" in result
        assert "0-9" not in result

    def test_idempotent_on_clean_text(self):
        text = "some unrelated instruction text"
        assert dkt_main.modify_prediction_text_to_error(text) == text
