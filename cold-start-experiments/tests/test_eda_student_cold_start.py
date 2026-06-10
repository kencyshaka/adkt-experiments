"""
Tests for cold-start-experiments/eda_student_cold_start.py

Covers the pure parsing / labelling / selection helpers. Plotting functions
need a dataframe + filesystem and are smoke-covered via the loader path only.
"""
import pandas as pd
import pytest
from conftest import eda


# ---------------------------------------------------------------------------
# parse_student_block
# ---------------------------------------------------------------------------

class TestParseStudentBlock:
    def _block(self):
        # 6-line block: sid / n / solutions / questions / passes / error_fields
        # NOTE: all error fields are non-empty here. parse_student_block filters
        # out empty error tokens *before* aligning, so an empty error field would
        # drop that attempt (see test_empty_error_field_is_dropped).
        return [
            "student_42",
            "3",
            "sol1,sol2,sol3",
            "0,1,2",
            "1,0,1",
            "2,3_4,5",
        ]

    def test_returns_one_row_per_attempt(self):
        df = eda.parse_student_block(self._block())
        assert len(df) == 3
        assert list(df["student_id"].unique()) == ["student_42"]

    def test_underscore_errors_split(self):
        df = eda.parse_student_block(self._block())
        assert df.iloc[1]["errors"] == ["3", "4"]

    def test_is_correct_parsed_as_int(self):
        df = eda.parse_student_block(self._block())
        assert list(df["is_correct"]) == [1, 0, 1]

    def test_truncates_to_min_length(self):
        # n says 5 but only 2 solutions present -> truncate to 2
        block = ["s1", "5", "a,b", "0,1", "1,1", "x,y"]
        df = eda.parse_student_block(block)
        assert len(df) == 2

    def test_question_to_assignment_mapping(self):
        df = eda.parse_student_block(self._block())
        # ASSIGNMENT_MAP: qid // 10 -> A{1+..}; qids 0,1,2 all map to A1
        assert all(a == "A1" for a in df["assignment"])

    def test_empty_error_field_is_dropped(self):
        # Documents the upstream quirk: a leading empty error token is filtered
        # before alignment, so the row count shrinks and the "0" branch is dead.
        block = ["s1", "3", "a,b,c", "0,1,2", "1,0,1", ",3,5"]
        df = eda.parse_student_block(block)
        assert len(df) == 2  # the empty error token dropped one attempt
        assert df.iloc[0]["errors"] == ["3"]


# ---------------------------------------------------------------------------
# load_6line_csv
# ---------------------------------------------------------------------------

class TestLoad6LineCsv:
    def test_parses_multiple_blocks(self, tmp_path):
        content = "\n".join([
            "s1", "2", "a,b", "0,1", "1,0", "2,3",
            "s2", "1", "c", "5", "1", "4",
        ])
        f = tmp_path / "data.csv"
        f.write_text(content)
        df = eda.load_6line_csv(f)
        assert set(df["student_id"]) == {"s1", "s2"}

    def test_empty_file_returns_empty_frame_with_columns(self, tmp_path):
        f = tmp_path / "empty.csv"
        f.write_text("")
        df = eda.load_6line_csv(f)
        assert df.empty
        assert "student_id" in df.columns


# ---------------------------------------------------------------------------
# error_label
# ---------------------------------------------------------------------------

class TestErrorLabel:
    def test_known_id_maps_to_label(self):
        # pick whatever the first mapped key is, and confirm it maps
        key = next(iter(eda.ERROR_MAP))
        assert eda.error_label(key) == eda.ERROR_MAP[key]

    def test_unknown_id_returns_input(self):
        assert eda.error_label("definitely_not_a_key") == "definitely_not_a_key"


# ---------------------------------------------------------------------------
# _apply_top_n
# ---------------------------------------------------------------------------

class TestApplyTopN:
    def test_returns_all_when_top_n_none(self):
        pivot = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        # default TOP_N_STUDENTS is None -> unchanged
        result = eda._apply_top_n(pivot)
        assert len(result) == len(pivot)

    def test_keeps_top_n_by_activity(self, monkeypatch):
        monkeypatch.setattr(eda, "TOP_N_STUDENTS", 1)
        pivot = pd.DataFrame({"x": [1, 10], "y": [1, 10]}, index=["low", "high"])
        result = eda._apply_top_n(pivot)
        assert list(result.index) == ["high"]
