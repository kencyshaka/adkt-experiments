# cold-start-experiments package

Cold-start analysis for the A-DKT experiments (new student / new problem
scenarios).

## What's here

| File | Purpose |
|------|---------|
| `run_cold_start.py` | **Runner** for cold-start *evaluation* — student, problem, or both |
| `eda_student_cold_start.py` | Standalone EDA + plotting for student cold-start (error long-tail, pass/fail, coverage, attempts-per-student, etc.) |

## Cold-start: student vs problem

There are two cold-start settings, and both are now runnable from this folder:

- **Student cold-start** — held-out *students*; metrics over their first N
  attempts. (`process_student_cold_start` / `evaluate_next_n_attempts_max100`)
- **Problem cold-start** — a held-out *assignment*; metrics for its questions.
  (`process_problem_cold_start` / `evaluate_problem_cold_start`)

The metric functions themselves live in `llm-errortracing/evaluation.py` (and an
analogous pair in `error-prediction/train/evaluation_general.py`). `run_cold_start.py`
**reuses** them — it does not re-implement any metric — so behaviour matches the
original `main.py` path that was driven by `model.cold_start: problem|student|both`.

## Running

### Cold-start evaluation (the runner)

Give it a predictions CSV (the same per-attempt table `main.py` produces at the
evaluate stage: `problem_id`, `assignment_id`, `error_class`, `target_errors`,
`grade`, `user_id`, ...) and the `error_indices.csv` mapping:

```bash
cd adkt-experiments/cold-start-experiments

# Problem cold-start for one held-out assignment
python run_cold_start.py --mode problem --assignment-id 487 \
    --predictions preds.csv --error-indices error_indices.csv

# Student cold-start
python run_cold_start.py --mode student \
    --predictions preds.csv --error-indices error_indices.csv

# Both (student once + problem cold-start over the standard assignment list)
python run_cold_start.py --mode both \
    --predictions preds.csv --error-indices error_indices.csv
```

Flags: `--result-path DIR` (outputs/plots), `--config config.yaml` (optional;
a minimal default is used otherwise), `--graph-matrix` (confusion-grid plots,
needs seaborn), `--wandb` (enable real logging — off/`WANDB_MODE=disabled` by
default so it runs without a W&B account).

> You can still run problem/student cold-start through the full LLM pipeline via
> `llm-errortracing/main.py` with `model.cold_start: problem|student|both`. The
> runner is the lightweight way to (re)evaluate an existing predictions file.

### Student cold-start EDA (descriptive plots)

```bash
python eda_student_cold_start.py   # edit input paths in main() first
```

## Tests

```bash
cd adkt-experiments
python3 -m pytest cold-start-experiments/tests/ -q
```

Covers the pure parsing/labelling helpers (`parse_student_block`,
`load_6line_csv`, `error_label`, `_apply_top_n`). matplotlib runs under the Agg
backend so no display is needed.

## Note on a parsing quirk

`parse_student_block` filters out empty error tokens *before* aligning the
columns, so an attempt with an empty error field is dropped and the
`errs = ["0"] if raw == ""` branch is effectively dead code. This behaviour is
preserved from the original and documented in `tests/` rather than changed.
