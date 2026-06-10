# packages/common

Shared utilities for A-DKT experiment packages.

## Modules

### `util.py`

Core utilities with lazy imports to avoid heavy dependencies at import time.

**Functions:**
- `load_yaml(path)` - Load YAML config file
- `load_config(path)` - Load and return dot-accessible config (Munch)
- `get_hf_token(env_var)` - Retrieve HuggingFace token from environment
- `ensure_dir(path)` - Create directory if not exists
- `set_random_seed(seed)` - Seed random/numpy/torch for reproducibility (lazy torch import)
- `process_error(error)` - Normalize error field to string
- `get_committed_errors(error_df, error)` - Map errors to descriptions and IDs
- `get_project_name(config)` - Determine wandb project name from config
- `get_model_name(config)` - Determine model name and training type
- `check_for_empty_error_class(df)` - Check for empty error classes in DataFrame
- `get_errorID_embeddings(error_indices, error, configs)` - Convert error string to one-hot vector

### `data_loader.py`

Dataset loading utilities.

**Functions:**
- `load_csv_safe(path, description)` - Load CSV with error handling
- `load_dataset_csvs(dataset_root, season, assignment_id, required_files)` - Load all standard dataset files
- `ensure_output_dir(base_path, season, assignment_id, category)` - Create output directory

## Usage

```python
from packages.common.util import load_config, set_random_seed
from packages.common.data_loader import load_dataset_csvs

config = load_config('config.yaml')
set_random_seed(42)
datasets = load_dataset_csvs('LLMs-ErrorTracing/dataset', 'Fall', 439)
```

## Design

**Lazy imports:** Heavy dependencies (torch, transformers, numpy) are imported inside functions only when needed, not at module import time. This keeps the import cost low.

**Defensive coding:** Functions handle missing files and edge cases gracefully with clear warnings.

**Minimal dependencies:** Only yaml and pandas required.
