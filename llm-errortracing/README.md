# packages/llm-errortracing

LLM-based code generation with error prediction.

## Status

✅ **Fully migrated:** `prompt_preparation.py` generates training prompts from student submission data.

## Modules

### `prompt_preparation.py`

Generates training prompts for LLM code generation from historical student submissions.

**Usage:**
```bash
PYTHONPATH=packages python3 packages/llm-errortracing/prompt_preparation.py \
  --dataset Fall/439 \
  --assignment 439 \
  --split train_502.csv
```

**Output:** CSV file with columns:
- `user_id` - student ID
- `grade` - final grade
- `problem_id` - problem being solved
- `input_text` - LLM prompt including student history
- `target_correctness` - 'pass' or 'fail'
- `target_errors` - error IDs (e.g., '0', '1_2')
- `raw_target_errors` - raw compiler messages
- `target_code` - reference solution code

### Key Features

- Uses actual dataset values (MainTable, CodeStates, error indices)
- Robust parsing of student submission blocks
- Supports multiple summary modes: code, ids, descriptions
- Handles error classification and tracing
- Generates multi-step prompts for training LLM models

## Testing

**Unit tests:**
```bash
pytest packages/llm-errortracing/tests/test_prompt_preparation.py -v
```

**Expected output:** Prompts CSV created in `LLMs-ErrorTracing/dataset/Fall/439/Error/`

## Future Work

- Migrate `main.py` (training/inference entry point)
- Migrate `model.py` (generation/extraction functions)
- Migrate `train.py` (SFT/PPO/ORPO training)
- Add support for different model architectures
- Integrate with wandb tracking
