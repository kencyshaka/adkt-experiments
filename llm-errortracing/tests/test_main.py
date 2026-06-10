"""
Tests for llm-errortracing/main.py

The orchestration in main() requires the full GPU/model stack and is out of
scope for unit testing. We test the GPU-free helpers that were extracted during
migration: get_gpu_info and _resolve_paths.
"""
import os
import subprocess
from unittest.mock import patch
import pytest
from conftest import main


# ---------------------------------------------------------------------------
# get_gpu_info
# ---------------------------------------------------------------------------

class TestGetGpuInfo:
    def test_returns_stdout_when_nvidia_smi_present(self):
        fake = subprocess.CompletedProcess(args=["nvidia-smi"], returncode=0,
                                           stdout="GPU 0: ok", stderr="")
        with patch.object(main.subprocess, "run", return_value=fake):
            assert main.get_gpu_info() == "GPU 0: ok"

    def test_handles_missing_nvidia_smi(self):
        with patch.object(main.subprocess, "run", side_effect=FileNotFoundError):
            out = main.get_gpu_info()
        assert "nvidia-smi command not found" in out


# ---------------------------------------------------------------------------
# _resolve_paths
# ---------------------------------------------------------------------------

def _cfg(prediction="code", generalisation=False):
    return {"overview": {"prediction": prediction, "generalisation": generalisation}}


class TestResolvePaths:
    def test_gpt2_uses_okt_dirs(self):
        out, model, result = main._resolve_paths(_cfg(), "GPT-2", "Fall", 439, 1)
        assert out == "../dataset/output/OKT/"
        assert model == "../model/OKT/"
        assert result == "../result/OKT/"

    def test_generalisation_paths_include_count(self):
        out, model, result = main._resolve_paths(
            _cfg(generalisation=True), "Mistral", "Fall", 439, 3)
        assert "general/Mistral_code_3" in out
        assert "general/Mistral_code_3" in model
        assert "general/Mistral_code_3" in result

    def test_default_paths_include_semester_and_assignment(self):
        out, model, result = main._resolve_paths(_cfg(), "Mistral", "Fall", 439, 1)
        assert "Mistral/Fall/439/code" in out
        assert "Mistral/Fall/439/code" in model
        assert "Mistral/Fall/439/code" in result

    def test_prediction_flows_into_path(self):
        out, _, _ = main._resolve_paths(_cfg(prediction="error"), "Mistral", "Spring", 487, 1)
        assert out.endswith("Mistral/Spring/487/error")
