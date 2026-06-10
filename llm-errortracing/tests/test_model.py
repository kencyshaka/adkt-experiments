"""
Tests for llm-errortracing/model.py

All tests run without GPU or real models. Heavy dependencies (torch, wandb,
transformers) are mocked by conftest.py before any module is imported.
"""
import math
import pandas as pd
import pytest
from conftest import model  # conftest pre-loads the module with mocked deps


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_question_df(problem_id="439", method_header="public int solve() {}"):
    # Matches the schema that get_question_details expects: ProblemID, Requirement, Method
    return pd.DataFrame([{
        "ProblemID": str(problem_id),
        "Requirement": "Test requirement",
        "Method": method_header,
    }])


def make_error_df():
    # extract_commited_errors expects columns "value" (error name) and "key" (error ID)
    return pd.DataFrame([
        {"value": "NullPointerException", "key": "E001"},
        {"value": "ArrayIndexOutOfBoundsException", "key": "E002"},
    ])


# ---------------------------------------------------------------------------
# parse_error_list
# ---------------------------------------------------------------------------

class TestParseErrorList:
    def test_parses_bracketed_list(self):
        result = model.parse_error_list("['error1', 'error2']")
        assert isinstance(result, list)
        assert len(result) == 2

    def test_handles_empty_list_string(self):
        assert model.parse_error_list("[]") == []

    def test_handles_unexpected_input_without_raising(self):
        result = model.parse_error_list("something unexpected")
        assert result is not None


# ---------------------------------------------------------------------------
# count_error_formats — smoke only
# ---------------------------------------------------------------------------

class TestCountErrorFormats:
    def test_runs_on_string(self):
        model.count_error_formats("['e1', 'e2']")  # must not raise

    def test_runs_on_empty_list(self):
        model.count_error_formats([])  # must not raise


# ---------------------------------------------------------------------------
# extract_code_ppo
# ---------------------------------------------------------------------------

class TestExtractCodePPO:
    def test_extracts_response_block(self):
        row = {"generated_code": "### Response:\npublic int foo() {\n  return 1;\n}"}
        result = model.extract_code_ppo(row)
        assert "public int foo()" in result

    def test_returns_input_when_no_match(self):
        row = {"generated_code": "some unstructured output"}
        assert model.extract_code_ppo(row) == "some unstructured output"

    def test_handles_empty_string(self):
        result = model.extract_code_ppo({"generated_code": ""})
        assert result is not None or result == ""


# ---------------------------------------------------------------------------
# extract_code_llama3
# ---------------------------------------------------------------------------

class TestExtractCodeLlama3:
    def _row(self, code):
        return {"generated_code": code, "problem_id": "439"}

    def test_extracts_after_code_marker(self):
        result = model.extract_code_llama3(
            self._row("### code:\n    return x + 1;\n"), make_question_df()
        )
        assert "return x + 1" in result

    def test_extracts_after_public_marker(self):
        result = model.extract_code_llama3(
            self._row("### public int foo() {\n    return 0;\n}\n"), make_question_df()
        )
        assert "return 0" in result

    def test_stops_at_ignore_keyword(self):
        code = "### code:\n    return 1;\ntotal attempts: 5\n    return 2;\n"
        result = model.extract_code_llama3(self._row(code), make_question_df())
        assert "return 2" not in result
        assert "return 1" in result

    def test_returns_none_for_nan(self):
        row = {"generated_code": float("nan"), "problem_id": "439"}
        assert model.extract_code_llama3(row, make_question_df()) is None

    def test_stops_before_new_public_method(self):
        code = "### code:\n    return 1;\npublic int other() {\n    return 2;\n}"
        result = model.extract_code_llama3(self._row(code), make_question_df())
        assert "other" not in result


# ---------------------------------------------------------------------------
# extract_stracoder_code
# ---------------------------------------------------------------------------

class TestExtractStrCoderCode:
    def _row(self, code):
        return {"generated_code": code, "problem_id": "439"}

    def _qdf(self):
        return make_question_df(method_header="public int solve() {}")

    def test_extracts_backtick_block(self):
        code = "Here is the code:\n```\n    return 42;\n```"
        assert "return 42" in model.extract_stracoder_code(self._row(code), self._qdf())

    def test_strips_java_language_tag(self):
        code = "```java\n    return 1;\n```"
        result = model.extract_stracoder_code(self._row(code), self._qdf())
        assert "java" not in result.split('\n')[0]

    def test_filler_when_no_code_block(self):
        result = model.extract_stracoder_code(self._row("No code block here."), self._qdf())
        assert "this code is empty" in result


# ---------------------------------------------------------------------------
# second_extract_code
# ---------------------------------------------------------------------------

class TestSecondExtractCode:
    def test_extracts_from_public_start(self):
        code = "preamble\npublic int foo() {\n    return 0;\n}"
        changed, result = model.second_extract_code(code)
        assert "public int foo()" in result

    def test_stops_at_inst_marker_and_sets_changed(self):
        code = "public int foo() {\n    return 0;\n[INST] stop here\n    return 1;\n}"
        changed, result = model.second_extract_code(code)
        assert "[INST]" not in result
        assert changed is True

    def test_unchanged_flag_when_no_stop_marker(self):
        code = "public int foo() {\n    return 0;\n}"
        changed, result = model.second_extract_code(code)
        assert changed is False
        assert "return 0" in result


# ---------------------------------------------------------------------------
# extract_commited_errors
# ---------------------------------------------------------------------------

class TestExtractCommitedErrors:
    def test_maps_known_error(self):
        result = model.extract_commited_errors(["NullPointerException"], make_error_df())
        assert result is not None

    def test_handles_empty_list(self):
        result = model.extract_commited_errors([], make_error_df())
        assert result is not None
