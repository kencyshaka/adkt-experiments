# A-DKT Monorepo — Migration Status

_Last updated: 2026-06-09_

## llm-errortracing — ✅ COMPLETE

All core modules migrated from `LLMs-ErrorTracing/src/` into
`adkt-experiments/llm-errortracing/`, with unit tests.

| Module | Status | Tests | Notes |
|--------|--------|-------|-------|
| `prompt_preparation.py` | ✅ | end-to-end | Needs full dataset on disk |
| `data_loader.py` | ✅ | 16 | `get_model_savename` made dict/Munch-safe |
| `model.py` | ✅ | 21 | Added 3 missing extractors + `get_question_details` import |
| `train.py` | ✅ | 10 | SFT/PPO/ORPO/DPO/seq2seq/multilabel |
| `evaluation.py` | ✅ | 15 | Added missing `import math`; graph_matrix/CodeBLEU lazy-imported |
| `main.py` | ✅ | 6 | Side effects moved out of import; pure helpers extracted |
| `data_processor.py` | ✅ | 5 | Dataset formatting/tokenization; `process_target_errors` tested |
| `dkt_main.py` | ✅ | 5 | Two-step DKT predictions; `modify_prediction_text_to_error` tested |
| `c2vRNNModel.py` | ✅ copied | — | Dependency of dkt_main |
| `graph_matrix.py` | ✅ copied | — | Dependency of evaluation |
| `evaluator/` (CodeBLEU) | ✅ copied | — | Dependency of evaluation |

**78 unit tests pass** (GPU-free, heavy deps mocked via `tests/conftest.py`).
Real installed deps used where it matters: numpy, pandas, scikit-learn, matplotlib.
`handle_t5_input_limit`, `load_tokenizer`, `load_model_and_tokenizer` were added to
`common/util.py` (the latter two with lazy transformers/unsloth imports).

### Bugs found & fixed during migration (caught by the new tests)
1. `model.py` was missing `generate_code_with_pipeline`, `extract_stracoder_code`,
   `extract_code_llama3` — added from the original.
2. `model.py` called `get_question_details` without importing it — added a
   module-level import with fallback.
3. `data_loader.get_model_savename` mixed `configs.model` (Munch) and
   `configs['key']` (dict) access — now works with either.
4. `evaluation.process_error` used `math` without importing it (previously leaked
   via `from util import *`) — added explicit `import math`.

### Refactors applied during migration
- `main.py`: module-level side effects (`wandb.login()`, `torch.cuda.empty_cache()`,
  GPU probe, `os.environ` mutation) moved into `setup_environment()` so the module
  is importable/testable.
- `main.py`: the `config` global vs `configs` parameter inconsistency is now
  bound explicitly (`config = configs`) at the top of `main()`.
- `main.py`: the large duplicated cold-start evaluation block in the two-step
  branch was extracted into `_evaluate_two_step()`; path resolution into the pure
  `_resolve_paths()`.
- `main.py`: `exit()` calls inside `main()` replaced with `return`.

### Known issues (NOT migration regressions)
- `dataset/CodeStates.csv` in the working tree is corrupted (`EOF inside string`),
  so the end-to-end `test_prompt_preparation.py` fails locally. This predates the
  migration and is a data-file problem, not a code problem.
- `evaluation.evaluate_next_n_attempts_max100` still contains a hard-coded
  absolute path and an `exit()` in the `graph_matrix` debug branch (preserved
  from the original — flag for cleanup).

### Dependencies (lazy-imported by main.py so importing main.py stays light)
- `data_processor.py` and `dkt_main.py` are now migrated. `main.py` still imports
  them lazily (`_lazy_data_processor`, `_lazy_dkt_main`) so the module imports
  without pulling torch/datasets unless a run actually needs them.

## error-prediction — ✅ COMPLETE

Migrated from `Future_Error_Prediction/src/` into
`adkt-experiments/error-prediction/`.

| Area | Status | Notes |
|------|--------|-------|
| `src/config.py`, `src/ProgSnap2.py` | ✅ | kept under `src/` subpackage so `from src.config import Config` works unchanged |
| `prepare/` (12 files) | ✅ | preprocessing + PEBG question-embedding pipeline |
| `train/` (33 files) | ✅ | run/run_general entry points, trainers, evaluation, loss, plus v*/sweep experimental variants |
| `tests/` | ✅ | 64 pass, 1 xfail |

**65 tests** (`error-prediction/tests/`):
- `test_util_eval.py` — 15 tests on pure threshold/metric/pass-fail helpers (real numpy + sklearn)
- `test_migration_smoke.py` — config/ProgSnap import + every migrated file compiles

### Migration changes
- Only edit to the copied train/prepare files: `sys.path` bootstrap `'..','..'` →
  `'..'` so the package root (where `src/` lives) is on the path. The 17
  `from src.config import Config` and 1 `from src.ProgSnap2 import ...` imports
  are unchanged.

### Known issues (NOT migration regressions)
- `train/x2.py` has a pre-existing `IndentationError` upstream (throwaway scratch
  file) — xfailed in the smoke test.
- `prepare/preprocessing_error.py` emits `SyntaxWarning: invalid escape sequence`
  for several regex patterns (should be raw strings) — pre-existing, harmless.
- Heavy deps (torch, seaborn, cbloss, wandb) required to actually run training;
  tests mock them.
- Skipped per request: `old_train/` and `mshaka@*/`.

## cold-start-experiments — ✅ COMPLETE

Holds the standalone cold-start *analysis* script plus a *runner* for cold-start
evaluation. The cold-start *metric functions* live in the functional packages
(`llm-errortracing/evaluation.py` and
`error-prediction/train/evaluation_general.py`); the runner reuses them rather
than duplicating logic.

| File | Source | Status |
|------|--------|--------|
| `run_cold_start.py` | new (reuses evaluation.py) | ✅ runner: student / problem / both |
| `eda_student_cold_start.py` | LLMs-ErrorTracing/src | ✅ standalone EDA/plotting |
| `tests/` | — | ✅ 21 tests |

### run_cold_start.py
Single CLI entry point so **problem** cold-start (not just student) is runnable
from this folder: `--mode student|problem|both`, `--predictions`,
`--error-indices`, `--assignment-id`, `--config`, `--graph-matrix`, `--wandb`.
wandb defaults to disabled so it runs without a W&B account. Mirrors the original
`main.py` path driven by `model.cold_start`.

### Note
- `parse_student_block` filters empty error tokens before column alignment, so an
  attempt with an empty error field is dropped and the `["0"]` branch is dead
  code. Preserved from the original; documented in the tests.

---

## Test totals (GPU-free, run locally)

| Suite | Result |
|-------|--------|
| `llm-errortracing/tests/` | 78 pass (+1 pre-existing data failure in prompt_preparation) |
| `error-prediction/tests/` | 64 pass, 1 xfail |
| `cold-start-experiments/tests/` | 21 pass |
| `test_integration.py` | all groups PASS |

Run everything: `python3 test_integration.py` from `adkt-experiments/`.
