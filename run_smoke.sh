#!/usr/bin/env bash
# Simple helper to run the llm-errortracing smoke harness
# Ensure Python can find the local `adkt-experiments` directory so `import common` works
export PYTHONPATH="$(pwd)/adkt-experiments"
python3 adkt-experiments/llm-errortracing/example_smoke.py
