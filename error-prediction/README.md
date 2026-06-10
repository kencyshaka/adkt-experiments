# error-prediction package

Future-error / correctness prediction experiments (Knowledge Tracing on the
CSEDM dataset), migrated from `Future_Error_Prediction/src/`.

## Structure

```
error-prediction/
├── src/                # shared config + dataset reader (importable as `src.*`)
│   ├── config.py       # Config class with all hyperparameters
│   └── ProgSnap2.py    # ProgSnap2Dataset reader
├── prepare/            # data preparation pipeline
│   ├── preprocessing_error.py    # select students + errors per attempt
│   ├── preprocessing.py          # generate DKT features
│   ├── path_extractor.py         # extract code2vec paths
│   ├── preprocessing_question.py # bipartite-graph question features
│   ├── run_pebg.py / pebg*.py / PNN*.py  # PEBG question embeddings
│   └── ...
├── train/              # KT model training + evaluation
│   ├── run.py / run_general.py   # training entry points
│   ├── config-driven trainers, c2vRNNModel*, dataloader, loss_function
│   ├── evaluation*.py, util_eval.py, util_loss.py
│   └── v*.py / *_general.py / sweep_*.py  # experimental variants
└── tests/              # GPU-free unit + smoke tests
```

## Pipeline (per upstream README)

1. **Prepare:** `prepare/preprocessing_error.py` → `preprocessing.py` →
   `path_extractor.py` → `preprocessing_question.py` → `run_pebg.py`
2. **Train:** `train/run.py` (or `run_general.py`), configured via `src/config.py`

## Running

```bash
cd adkt-experiments/error-prediction
python train/run.py            # uses src/config.py
```

The `train/` and `prepare/` scripts bootstrap `sys.path` to add the package root,
so `from src.config import Config` and sibling imports (`from evaluation import ...`)
resolve. This requires the heavy deps (torch, wandb, seaborn, cbloss) to be
installed in the runtime environment.

## Tests

```bash
cd adkt-experiments
python3 -m pytest error-prediction/tests/ -q
```

- `test_util_eval.py` — pure threshold/metric/pass-fail helpers (real numpy + sklearn)
- `test_migration_smoke.py` — config import + every migrated file compiles

## Migration notes

- `src/config.py` and `src/ProgSnap2.py` are kept under a `src/` subpackage so the
  original `from src.config import Config` imports work unchanged. The only edit to
  the migrated train/prepare files was the `sys.path` bootstrap (`../..` → `..`)
  to point at this package root.
- `train/x2.py` has a pre-existing `IndentationError` upstream (throwaway scratch
  file); it is xfailed in the smoke test, not fixed.
- `prepare/preprocessing_error.py` emits `SyntaxWarning: invalid escape sequence`
  for several regex patterns (should be raw strings) — pre-existing, harmless.
- **Not migrated** (per request): `Future_Error_Prediction/src/old_train/` and the
  `mshaka@*/` remote folder (archived/junk).
