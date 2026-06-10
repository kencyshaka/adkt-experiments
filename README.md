# A-DKT Experiments Monorepo

Unified codebase for the A-DKT research experiments, merged from two original
repositories (`LLMs-ErrorTracing` and `Future_Error_Prediction`).

## Packages

| Package | What it does | Config system |
|---------|--------------|---------------|
| `common/` | Shared utilities (config loading, seeding, model/tokenizer loading, error helpers) | — |
| `llm-errortracing/` | LLM-based error tracing: prompt prep, generation, SFT/PPO/ORPO/DPO training, evaluation | **YAML** (`config.yaml`) |
| `error-prediction/` | Knowledge-Tracing models for future-error prediction (CSEDM) | **Python** (`src/config.py`) |
| `cold-start-experiments/` | Standalone cold-start EDA / analysis | edit script `main()` |

Each package has its own `README.md` with details; this file is the front door.

```
adkt-experiments/
├── common/                     # shared helpers (util.py, data_loader.py)
├── llm-errortracing/
│   ├── config.example.yaml     # <-- copy to config.yaml and edit
│   ├── main.py                 # training / inference entry point
│   ├── prompt_preparation.py   # build prompts from the dataset
│   ├── model.py train.py evaluation.py data_loader.py data_processor.py dkt_main.py
│   └── tests/
├── error-prediction/
│   ├── src/config.py           # <-- the Config class you edit
│   ├── prepare/                # data preparation pipeline
│   ├── train/                  # run.py / run_general.py + trainers
│   └── tests/
├── cold-start-experiments/
│   ├── eda_student_cold_start.py
│   └── tests/
├── test_integration.py         # runs every package's test suite
└── MIGRATION_STATUS.md         # what was migrated and how
```

## Reproducing this work

End-to-end, from a fresh clone to running an experiment:

```bash
# 1. Clone
git clone <repo-url> adkt-experiments
cd adkt-experiments

# 2. Sanity-check the code (no GPU, no dataset needed)
pip install -r requirements-dev.txt
python3 test_integration.py            # all suites should pass

# 3. Install the training/inference stack (GPU machine)
pip install -r requirements.txt        # torch 2.4.0, transformers 4.44.2, ...

# 4. CodeBLEU parser (needed for code-similarity rewards/metrics)
#    A prebuilt my-languages.so is committed. If it doesn't load on your
#    platform, rebuild it:
#      cd llm-errortracing/evaluator/CodeBLEU/parser && python3 build.py && cd -

# 5. Get the dataset (not redistributed here — see "Data" below) and place it
#    where the configs expect it (e.g. ../dataset/<season>/<assignment>/...).

# 6. Configure and run (see "Running each package" below)
cp llm-errortracing/config.example.yaml llm-errortracing/config.yaml
#   edit config.yaml: set model.access_token, model.name, the flags you want
cd llm-errortracing && python3 main.py
```

**Data.** The CSEDM dataset is large/licensed and is **not** included in this
repo. Obtain it separately and point the configs at it (`overview.season`,
`overview.assignment`, and the `../dataset/...` paths). To share a small
reproducible sample alongside the code, force-add it past `.gitignore`:
`git add -f path/to/sample.csv`.

**Environments.** Two are required and are **mutually incompatible**:
the main stack (Python 3.10, `requirements.txt`) and the legacy PEBG
question-embedding prep step (Python 3.7 + TensorFlow 1.15,
`requirements-pebg.txt`) — use a separate virtualenv/conda env for the latter.

**Determinism.** Seeds are set via `common.util.set_random_seed` (driven by the
`seed` config field). Exact reproducibility also depends on matching the pinned
library versions and CUDA/GPU; results may vary slightly across hardware.

## Installation

Three requirements files, pinned to the exact versions captured by Weights &
Biases from the real runs:

| File | Use for | Python |
|------|---------|--------|
| `requirements.txt` | training / inference (llm-errortracing + error-prediction `train/`) | 3.10 |
| `requirements-pebg.txt` | **legacy** PEBG question-embedding prep (`error-prediction/prepare/`) — TF 1.15, **separate env** | 3.7 |
| `requirements-dev.txt` | GPU-free unit tests only | any recent |

```bash
# Run the test suite (no GPU):
pip install -r requirements-dev.txt

# Train / run inference (GPU stack, torch 2.4.0 etc.):
pip install -r requirements.txt

# Only for the PEBG prep step — use a SEPARATE Python 3.7 env (TF1.15):
#   conda create -n pebg python=3.7 -y && conda activate pebg
#   pip install -r requirements-pebg.txt
```

The heavy deps in `requirements.txt` are required for real runs but **not** for
the unit tests — each package's `tests/conftest.py` mocks them, while
numpy/pandas/scikit-learn/matplotlib run for real so metrics are genuinely
verified.

---

## Two configuration systems

### 1. llm-errortracing → YAML

`main.py` reads `config.yaml` from its own directory. Start from the template:

```bash
cd adkt-experiments/llm-errortracing
cp config.example.yaml config.yaml
# edit config.yaml: set model.access_token, choose model.name, set the flags below
```

The config is one big dict with a few important switches:

| Key | Meaning |
|-----|---------|
| `overview.prediction` | `code` \| `error` \| `correctness` — what the model predicts |
| `overview.assignment`, `season`, `num_assignments` | which dataset slice |
| `model.name` | HF model id (Mistral / Llama-3 / CodeLlama / StarCoder / CodeT5) |
| `model.access_token` | your HF token (or use `huggingface-cli login` and leave blank) |
| `model.train` | `true` = fine-tune, `false` = inference/evaluation |
| `model.with_PPO / with_DPO / with_ORPO / with_Multi` | pick the training objective |
| `model.cold_start` | `student` \| `problem` \| `both` |
| `inference.*` | which inference stages run when `train: false` — `generate`, `extract`, `error_report`, `evaluate`, `two-step-prediction` |
| `epochs`, `batch_size`, `lr`, `temperature`, `max_output_tokens`, ... | hyperparameters |

**The inference pipeline is staged** — set the `inference.*` flags for the
stages you want, and run them in order across runs:
`generate` → `extract` → `error_report` → `evaluate`.

### 2. error-prediction → Python `Config` class

There is no YAML; you edit `error-prediction/src/config.py` directly. Key fields:

| Field | Meaning |
|-------|---------|
| `model_type` | `DKT` \| `Code-DKT` \| `E-Code-DKT` \| `R-Code-DKT` \| `P-Code-DKT` |
| `Prediction` | `ErrorIDs` \| `Performance` |
| `loss_type` | `BCE-1`, `FL`, `CBloss`, `DBloss`, ... |
| `cold_start` | `None` \| `student` \| `problem` |
| `assignment`, `assignment_list`, `number_of_assignments` | dataset slice |
| `general`, `train_errors_only`, `two_step` | task variants |
| `single_threshold`, `dynamic`, `threshold_1..8` | decision-threshold strategy |
| `bs`, `epochs`, `lr`, `hidden`, `layers` | training hyperparameters |

---

## Running each package

### llm-errortracing

Everything is driven by `config.yaml` (`overview.assignment`, `overview.season`,
`overview.summary`, the `model.*` flags, the `inference.*` stages, …). There are
no command-line flags.

```bash
cd adkt-experiments/llm-errortracing
cp config.example.yaml config.yaml   # first time only; then edit it

# 1) Generate prompts from the dataset (no GPU needed)
python3 prompt_preparation.py

# 2) Train or run inference (GPU; driven entirely by config.yaml)
python3 main.py
```

> Migration note: during the incremental migration, `prompt_preparation.py`
> still reads its config **and** dataset from the original
> `LLMs-ErrorTracing/src/` tree (config.yaml + `../dataset/...`), while `main.py`
> reads the **local** `config.yaml` in this folder. Keep the two in sync, or
> point both at the same dataset, until `prompt_preparation.py` is switched over.

`main.py` decides what to do from the config: `model.train: true` fine-tunes
with the objective you enabled; `model.train: false` runs the enabled
`inference.*` stages. Outputs/checkpoints/results go under `model/`, `result/`,
`dataset/output/` (paths derived in `_resolve_paths`).

### error-prediction

Follow the pipeline (see `error-prediction/README.md` for the full chain):

```bash
cd adkt-experiments/error-prediction

# Prepare data
python3 prepare/preprocessing_error.py
python3 prepare/preprocessing.py
python3 prepare/path_extractor.py
python3 prepare/preprocessing_question.py
python3 prepare/run_pebg.py

# Train (reads src/config.py)
python3 train/run.py            # or train/run_general.py
```

### cold-start-experiments

Run cold-start **evaluation** (student / problem / both) on a predictions CSV —
reuses the metric functions in `llm-errortracing/evaluation.py`:

```bash
cd adkt-experiments/cold-start-experiments

python3 run_cold_start.py --mode problem --assignment-id 487 \
    --predictions preds.csv --error-indices error_indices.csv
# --mode student | problem | both ; --config, --graph-matrix, --wandb optional
```

Standalone descriptive EDA plots for student cold-start:

```bash
python3 eda_student_cold_start.py   # edit input paths in main() first
```

---

## Testing

Run the whole suite (each package in its own subprocess):

```bash
cd adkt-experiments
python3 test_integration.py
```

Or a single package:

```bash
cd adkt-experiments
python3 -m pytest llm-errortracing/tests/ -q
python3 -m pytest error-prediction/tests/ -q
python3 -m pytest cold-start-experiments/tests/ -q
```

> Note: run packages **separately** — a single combined `pytest` over all of
> them collides on duplicate module names (e.g. each package has its own
> `evaluation.py` loaded by file path). The integration harness handles this by
> using subprocesses.

Tests are GPU-free: heavy deps are mocked in each package's `tests/conftest.py`,
while numpy/pandas/scikit-learn/matplotlib run for real so metrics are genuinely
verified.

---

## Notes & conventions

- Package directories use hyphens, so they are **not** importable as Python
  packages. Scripts bootstrap `sys.path` to import siblings and `common`.
- Shared helpers live in `common/util.py` (`load_config`, `set_random_seed`,
  `load_tokenizer`, `load_model_and_tokenizer`, `handle_t5_input_limit`, error
  helpers). Prefer importing from there.
- **Never commit real Hugging Face tokens.** Use `config.yaml` locally (keep it
  out of version control) or `huggingface-cli login`.
- See `MIGRATION_STATUS.md` for exactly what was migrated, bugs fixed, and known
  pre-existing issues.
