"""
Cold-start evaluation runner (student / problem / both).

This is the single entry point for running cold-start evaluation outside the
full llm-errortracing inference pipeline. It does NOT re-implement any metrics —
it reuses the already-migrated functions in
`llm-errortracing/evaluation.py`:

    * process_student_cold_start(df, error_df, filename, config)
    * process_problem_cold_start(df, error_df, result_path, config, assignment_id)

It takes a predictions CSV (the same kind main.py produces at the evaluate
stage: one row per attempt with prediction + ground-truth columns such as
`problem_id`, `assignment_id`, `error_class`, `target_errors`, `grade`,
`user_id`, ...) plus the `error_indices.csv` mapping, and runs the chosen
cold-start evaluation.

Examples
--------
    # Problem cold-start for a held-out assignment
    python run_cold_start.py --mode problem --assignment-id 487 \
        --predictions preds.csv --error-indices error_indices.csv

    # Student cold-start
    python run_cold_start.py --mode student \
        --predictions preds.csv --error-indices error_indices.csv

    # Both (loops the standard assignment list for problem cold-start)
    python run_cold_start.py --mode both \
        --predictions preds.csv --error-indices error_indices.csv

By default wandb is run in 'disabled' mode (the eval functions log to wandb);
pass --wandb to enable real logging.
"""
import os
import sys
import argparse

import pandas as pd

# --- Make the migrated evaluation module + common importable -----------------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ADKT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_LLM = os.path.join(_ADKT, "llm-errortracing")
for _p in (_ADKT, _LLM, _THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

ASSIGNMENT_LIST = [439, 487, 492, 494, 502]


def _default_config(graph_matrix=False):
    """Minimal config object the cold-start functions need.

    The cold-start evaluation functions only read `config.model['graph_matrix']`.
    Plotting (graph_matrix=True) additionally pulls seaborn via graph_matrix.py,
    so it defaults to False here.
    """
    try:
        from common.util import Munch
    except Exception:
        class Munch(dict):
            __getattr__ = dict.get
    cfg = Munch()
    cfg.model = {"graph_matrix": graph_matrix}
    return cfg


def load_config(path, graph_matrix=False):
    if not path:
        return _default_config(graph_matrix)
    from common.util import load_config as _load
    cfg = _load(path)
    # ensure the key the eval code reads exists
    if "graph_matrix" not in cfg.model:
        cfg.model["graph_matrix"] = graph_matrix
    return cfg


def run(predictions, error_indices, mode, assignment_id, result_path, config):
    """Dispatch to the migrated cold-start evaluation functions."""
    import evaluation  # llm-errortracing/evaluation.py

    df = pd.read_csv(predictions)
    error_df = pd.read_csv(error_indices)

    # Map problem_id -> assignment_id if a question file isn't already applied
    if "assignment_id" not in df.columns and "problem_id" in df.columns:
        print("warning: 'assignment_id' column missing; problem cold-start needs it.")

    os.makedirs(result_path, exist_ok=True)

    if mode == "student":
        filename = f"cold_start_student"
        evaluation.process_student_cold_start(df, error_df, filename, config)
    elif mode == "problem":
        if assignment_id is None:
            raise SystemExit("--assignment-id is required for --mode problem")
        evaluation.process_problem_cold_start(df, error_df, result_path, config, assignment_id)
    elif mode == "both":
        # student once, then problem cold-start per held-out assignment
        evaluation.process_student_cold_start(df, error_df, "cold_start_student", config)
        for ass_id in ASSIGNMENT_LIST:
            print(f"{'-'*15} problem cold-start for assignment {ass_id}")
            evaluation.process_problem_cold_start(df, error_df, result_path, config, ass_id)
    else:
        raise SystemExit(f"unknown mode: {mode}")


def build_parser():
    p = argparse.ArgumentParser(description="Run cold-start evaluation (student/problem/both).")
    p.add_argument("--predictions", required=True, help="predictions CSV (one row per attempt)")
    p.add_argument("--error-indices", required=True, help="error_indices.csv (key,value mapping)")
    p.add_argument("--mode", choices=["student", "problem", "both"], default="both")
    p.add_argument("--assignment-id", type=int, default=None,
                   help="held-out assignment id (required for --mode problem)")
    p.add_argument("--result-path", default="./cold_start_results",
                   help="directory for output files/plots")
    p.add_argument("--config", default=None,
                   help="optional config.yaml; if omitted a minimal default is used")
    p.add_argument("--graph-matrix", action="store_true",
                   help="enable confusion-grid plots (needs seaborn)")
    p.add_argument("--wandb", action="store_true",
                   help="enable real wandb logging (default: disabled)")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)

    # The eval functions log to wandb; disable it unless explicitly requested.
    if not args.wandb:
        os.environ.setdefault("WANDB_MODE", "disabled")
    import wandb
    wandb.init(project="adkt-cold-start", mode=("online" if args.wandb else "disabled"))

    config = load_config(args.config, graph_matrix=args.graph_matrix)
    run(args.predictions, args.error_indices, args.mode,
        args.assignment_id, args.result_path, config)
    print("Cold-start evaluation complete.")


if __name__ == "__main__":
    main()
