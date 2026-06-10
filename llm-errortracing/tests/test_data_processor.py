"""
Tests for llm-errortracing/data_processor.py

Only the pure helper `process_target_errors` is unit-tested here; the dataset
formatting/tokenization paths require a real tokenizer + HF Datasets and a GPU.
"""
import pytest
from conftest import data_processor


class TestProcessTargetErrors:
    def _error_dict(self):
        return {0: "No error", 1: "NullPointer", 2: "ArrayIndex", 3: "TypeMismatch"}

    def test_zero_maps_to_no_error(self):
        result = data_processor.process_target_errors("0", self._error_dict())
        assert result == ["No error"]

    def test_single_error_id(self):
        result = data_processor.process_target_errors("2", self._error_dict())
        assert result == ["ArrayIndex"]

    def test_underscore_separated_ids(self):
        result = data_processor.process_target_errors("1_2_3", self._error_dict())
        assert result == ["NullPointer", "ArrayIndex", "TypeMismatch"]

    def test_unknown_id_maps_to_none(self):
        result = data_processor.process_target_errors("9", self._error_dict())
        assert result == [None]

    def test_strips_whitespace_around_zero(self):
        result = data_processor.process_target_errors("  0 ", self._error_dict())
        assert result == ["No error"]
