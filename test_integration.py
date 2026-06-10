#!/usr/bin/env python3
"""Integration test harness for A-DKT monorepo packages.

This script validates that all packages can be imported and that core functionality works.
"""

import sys
import os
import subprocess

# Ensure the repo root (parent of adkt-experiments/) is on sys.path
repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

# Allow importing as 'adkt_experiments' even though folder is 'adkt-experiments'
adkt_exp_path = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, adkt_exp_path)

def test_imports():
    """Test that all packages can be imported."""
    print("\n=== Testing Package Imports ===")
    try:
        from common import util
        print("✓ common.util imported successfully")
    except Exception as e:
        print(f"✗ Failed to import common.util: {e}")
        return False

    try:
        from common import data_loader
        print("✓ common.data_loader imported successfully")
    except Exception as e:
        print(f"✗ Failed to import common.data_loader: {e}")
        return False

    return True


def test_util_functions():
    """Test that core util functions work."""
    print("\n=== Testing Core Utilities ===")
    try:
        from common.util import (
            load_yaml, load_config, get_hf_token, ensure_dir,
            set_random_seed, process_error, get_committed_errors
        )
        print("✓ All util functions imported")

        # Test set_random_seed
        set_random_seed(42)
        print("✓ set_random_seed(42) executed")

        # Test process_error
        assert process_error(None) == '-1'
        assert process_error(5) == '5'
        print("✓ process_error() works correctly")

        # Test load_yaml (non-existent file should return None)
        result = load_yaml('/nonexistent/file.yaml')
        assert result is None
        print("✓ load_yaml() handles missing files gracefully")

        return True
    except Exception as e:
        print(f"✗ Util function test failed: {e}")
        return False


def test_llm_errortracing_unit_tests():
    """Run the migrated llm-errortracing module unit tests via pytest.

    Excludes test_prompt_preparation.py which requires the full (uncorrupted)
    dataset on disk; that is an end-to-end test, run separately on the server.
    """
    print("\n=== Testing llm-errortracing modules (model/data_loader/train/evaluation/main) ===")
    try:
        cmd = [
            'pytest', '-q',
            'llm-errortracing/tests/test_model.py',
            'llm-errortracing/tests/test_data_loader.py',
            'llm-errortracing/tests/test_train.py',
            'llm-errortracing/tests/test_evaluation.py',
            'llm-errortracing/tests/test_main.py',
            'llm-errortracing/tests/test_data_processor.py',
            'llm-errortracing/tests/test_dkt_main.py',
        ]
        adkt_exp_dir = os.path.dirname(os.path.abspath(__file__))
        result = subprocess.run(cmd, cwd=adkt_exp_dir, capture_output=True, text=True)
        if result.returncode == 0:
            print("✓ llm-errortracing unit tests passed")
            print(result.stdout.strip().splitlines()[-1] if result.stdout.strip() else "")
            return True
        else:
            print(f"✗ llm-errortracing unit tests failed:\n{result.stdout}\n{result.stderr}")
            return False
    except Exception as e:
        print(f"✗ Failed to run llm-errortracing unit tests: {e}")
        return False


def test_error_prediction_unit_tests():
    """Run the migrated error-prediction unit + smoke tests via pytest."""
    print("\n=== Testing error-prediction modules (util_eval + migration smoke) ===")
    try:
        cmd = ['pytest', '-q', 'error-prediction/tests/']
        adkt_exp_dir = os.path.dirname(os.path.abspath(__file__))
        result = subprocess.run(cmd, cwd=adkt_exp_dir, capture_output=True, text=True)
        if result.returncode == 0:
            print("✓ error-prediction unit tests passed")
            print(result.stdout.strip().splitlines()[-1] if result.stdout.strip() else "")
            return True
        else:
            print(f"✗ error-prediction unit tests failed:\n{result.stdout}\n{result.stderr}")
            return False
    except Exception as e:
        print(f"✗ Failed to run error-prediction unit tests: {e}")
        return False


def test_cold_start_unit_tests():
    """Run the migrated cold-start-experiments unit tests via pytest."""
    print("\n=== Testing cold-start-experiments modules (EDA helpers) ===")
    try:
        cmd = ['pytest', '-q', 'cold-start-experiments/tests/']
        adkt_exp_dir = os.path.dirname(os.path.abspath(__file__))
        result = subprocess.run(cmd, cwd=adkt_exp_dir, capture_output=True, text=True)
        if result.returncode == 0:
            print("✓ cold-start-experiments unit tests passed")
            print(result.stdout.strip().splitlines()[-1] if result.stdout.strip() else "")
            return True
        else:
            print(f"✗ cold-start-experiments unit tests failed:\n{result.stdout}\n{result.stderr}")
            return False
    except Exception as e:
        print(f"✗ Failed to run cold-start-experiments unit tests: {e}")
        return False


def main():
    """Run all integration tests."""
    print("=" * 60)
    print("A-DKT Monorepo Integration Test Suite")
    print("=" * 60)

    results = []
    results.append(("Package Imports", test_imports()))
    results.append(("Core Utilities", test_util_functions()))
    results.append(("LLM Error Tracing Modules", test_llm_errortracing_unit_tests()))
    results.append(("Error Prediction Modules", test_error_prediction_unit_tests()))
    results.append(("Cold Start Modules", test_cold_start_unit_tests()))

    print("\n" + "=" * 60)
    print("Test Results Summary")
    print("=" * 60)
    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: {name}")

    all_passed = all(result[1] for result in results)
    print("=" * 60)
    if all_passed:
        print("All tests passed! ✓")
        return 0
    else:
        print("Some tests failed! ✗")
        return 1


if __name__ == "__main__":
    sys.exit(main())
