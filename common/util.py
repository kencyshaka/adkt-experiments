"""Minimal shared utilities for the A-DKT packages.

Purpose: small helpers to load YAML config and read required env vars. When we migrate code, we'll expand this module
and move commonly used functions (data loaders, evaluation helpers) here.
"""

import os
import yaml

# Prefer munch.Munch for dot-accessible dicts, but provide a lightweight fallback to avoid
# adding extra runtime dependencies during the incremental migration.
try:
    from munch import Munch  # type: ignore
except Exception:
    class Munch(dict):
        """A very small fallback that provides attribute access to dict keys."""
        def __getattr__(self, item):
            try:
                val = self[item]
            except KeyError:
                raise AttributeError(item)
            if isinstance(val, dict):
                return Munch(val)
            return val
        def __setattr__(self, key, value):
            self[key] = value


def load_yaml(path):
    """Load a YAML file and return a dict. Returns None if file not found."""
    if not os.path.exists(path):
        return None
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def get_hf_token(env_var="HF_TOKEN"):
    """Return HuggingFace token from environment var (preferred) or None."""
    return os.environ.get(env_var)


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def load_config(path):
    """Load a YAML config file and return a Munch (dot-accessible) object or None if missing."""
    if not os.path.exists(path):
        return None
    with open(path, 'r') as f:
        data = yaml.safe_load(f)
    return Munch(data)


def process_error(error):
    """Normalize error field to string; return '-1' for missing/NaN values."""
    import math
    if isinstance(error, int):
        error = str(error)

    if isinstance(error, float) and math.isnan(error):
        return '-1'

    if error is None:
        return '-1'

    return str(error)


def get_committed_errors(error_df, error):
    """Return (descriptions_list, ids_list) for committed errors using a small, safe lookup.

    This mirrors a subset of functionality from the original repo but avoids heavy imports.
    """
    if error is None:
        return (['invalid'], [-1])

    e = process_error(error)
    if e == '-1':
        return (['No errors'], [0])

    parts = [p for p in e.split('_') if p != '']
    descriptions = []
    ids = []
    for p in parts:
        try:
            pid = int(p)
        except Exception:
            continue
        # Try matching by 'value' or 'key' in the error_df safely
        if 'value' in error_df.columns:
            row = error_df[error_df['value'] == pid]
        elif 'key' in error_df.columns:
            row = error_df[error_df['key'] == pid]
        else:
            row = error_df

        if not row.empty:
            desc = row.iloc[0].get('description', str(pid))
            val = row.iloc[0].get('value', row.iloc[0].get('key', pid))
            descriptions.append(desc)
            try:
                ids.append(int(val))
            except Exception:
                ids.append(pid)
        else:
            descriptions.append(str(pid))
            ids.append(pid)

    return descriptions, ids


def set_random_seed(seed: int):
    """Set seeds for python, numpy and torch if available. Lazy-imports torch to avoid hard dependency at import time."""
    import random as _random
    _random.seed(seed)
    try:
        import numpy as _np
        _np.random.seed(seed)
    except Exception:
        pass

    try:
        import torch as _torch
        _torch.manual_seed(seed)
        if _torch.cuda.is_available():
            _torch.cuda.manual_seed_all(seed)
        _torch.backends.cudnn.deterministic = True
        _torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def get_project_name(config):
    # lightweight mapping of config to project name
    try:
        if config.model['train']:
            return "General_Fine_Tuning_LLM"
        if not config.model['train'] and not config.inference.get('EDA', False):
            if config.model.get('cold_start') == 'problem':
                return "General_ColdStart_Problem_LLM"
            if config.model.get('cold_start') == 'student':
                return "General_ColdStart_Student_LLM"
            return "General_Inference_LLM"
        if not config.model['train'] and config.inference.get('EDA', False):
            return "General_EDA_LLM"
    except Exception:
        pass
    return "unknown_project"


def get_model_name(config):
    try:
        isTrained = "SFT"
        if config.model.get('with_PPO'):
            isTrained = "PPO"
        elif config.model.get('with_ORPO'):
            isTrained = "ORPO"
        elif config.model.get('with_DPO'):
            isTrained = "DPO"

        name = config.model.get('name', '')
        if "CodeLlama" in name:
            if "13b" in name:
                return "CodeLlama-13b", isTrained
            if "34b" in name:
                return "CodeLlama-34b", isTrained
            return "CodeLlama-7b", isTrained
        if "Llama-3" in name:
            return "Llama-3", isTrained
        if "Mistral" in name:
            return "Mistral", isTrained
        if "starcoder" in name:
            return "StarCoder", isTrained
        if "codet5" in name:
            return "CodeT5", isTrained
        return "GPT-2", "OKT"
    except Exception:
        return "unknown", "unknown"


def check_for_empty_error_class(df):
    # ported with minimal changes; expects pandas DataFrame
    try:
        empty_error_class = False
        if df['error_class'].isna().any():
            empty_error_class = True
        elif (df['error_class'].apply(lambda x: x == '')).sum() != 0:
            empty_error_class = True
        elif (df['error_list'].apply(lambda x: x == '[]')).sum():
            empty_error_class = True

        empty_rows_count = (df['error_class'].apply(lambda x: x == '')).sum()
        if empty_rows_count == 0:
            empty_error_class = False

        empty_rows_count_2 = (df['error_list'].apply(lambda x: x == '[]')).sum()
        print(f'The number of empty rows in the column "error_class" is: {empty_rows_count}, error_list {empty_rows_count_2}')

        return empty_error_class
    except Exception:
        return False


def get_errorID_embeddings(error_indices: dict, error, configs):
    """Convert an error string like '1_2' into a one-hot vector of size configs.top_error_size.

    This function lazy-imports numpy and is defensive about malformed errors.
    """
    import math
    try:
        import numpy as _np
    except Exception:
        _np = None

    e = process_error(error)
    if e == '-1':
        return None

    if '_' in e:
        parts = [p for p in e.split('_') if p != '-1' and p != '']
        if not parts:
            return None
        error_ids = [int(p) for p in parts]
    else:
        try:
            error_ids = [int(e)]
        except Exception:
            return None

    # map via mapping dict provided as error_indices
    try:
        mapped = [error_indices.get(int(i), -1) for i in set(error_ids)]
    except Exception:
        mapped = []

    if not _np:
        # return simple list if numpy not available
        vec = [0] * int(getattr(configs, 'top_error_size', 10))
        for idx in mapped:
            if 0 <= idx < len(vec):
                vec[idx] = 1
        return vec

    vector_size = int(getattr(configs, 'top_error_size', 10))
    vector = _np.zeros((1, vector_size))
    for idx in mapped:
        if 0 <= idx < vector_size:
            vector[0, idx] = 1
    return vector.tolist()[0]


# ---------------------------------------------------------------------------
# Model / tokenizer loading (heavy deps imported lazily so this module stays
# importable without transformers / unsloth installed).
# ---------------------------------------------------------------------------

def load_tokenizer(configs):
    """Load a HuggingFace tokenizer for the configured model."""
    from transformers import AutoTokenizer
    model_name = configs.model['name']
    access_token = configs.model['access_token']
    print(f"Downloading tokenizer for {model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, token=access_token)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def load_model_and_tokenizer(configs, quantization_config, model_path):
    """Load a model + tokenizer per config (unsloth / quantized / seq2seq / multilabel)."""
    import torch
    from transformers import (
        AutoModelForCausalLM, AutoModelForSeq2SeqLM,
        AutoModelForSequenceClassification, AutoTokenizer,
    )

    model_name = configs.model['name']
    access_token = configs.model['access_token']
    print(f"Downloading model {model_name} ... quantize={configs.model['quantize']}")

    load_in_4bit = bool(configs.model['quantize'])

    if configs.model['unsloth']:
        from unsloth import FastLanguageModel
        if configs.model['fine-tuned_model']:
            model_name = model_path
            print(f"Extracting model using unsloth from a finetuned version at {model_name}")
        print(f"Extracting model using unsloth from {model_name}")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_name,
            max_seq_length=configs.max_seq_length,
            dtype=None,
            load_in_4bit=load_in_4bit,
            token=access_token,
        )
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        return model, tokenizer

    if configs.model['quantize']:
        if "codet5" in model_name:
            if configs.model['with_Multi']:
                model = AutoModelForSequenceClassification.from_pretrained(
                    model_name, low_cpu_mem_usage=True, trust_remote_code=True,
                    torch_dtype=torch.bfloat16, num_labels=10,
                )
            model = AutoModelForSeq2SeqLM.from_pretrained(
                model_name, torch_dtype=torch.float16, low_cpu_mem_usage=True,
                trust_remote_code=True, quantization_config=quantization_config,
                device_map="auto",
            )
        elif configs.model['with_Multi']:
            model = AutoModelForSequenceClassification.from_pretrained(
                model_name, quantization_config=quantization_config,
                token=access_token, torch_dtype=torch.bfloat16, num_labels=10,
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_name, token=access_token, torch_dtype=torch.bfloat16,
                quantization_config=quantization_config, device_map="auto",
            )
    else:
        if "codet5" in model_name:
            if configs.model['with_Multi']:
                model = AutoModelForSequenceClassification.from_pretrained(
                    model_name, low_cpu_mem_usage=True, trust_remote_code=True,
                    torch_dtype=torch.bfloat16, num_labels=10,
                )
            model = AutoModelForSeq2SeqLM.from_pretrained(
                model_name, torch_dtype=torch.float16, low_cpu_mem_usage=True,
                trust_remote_code=True, device_map="auto",
            )
        elif configs.model['with_Multi']:
            model = AutoModelForSequenceClassification.from_pretrained(
                model_name, token=access_token, torch_dtype=torch.bfloat16,
                num_labels=10,
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_name, token=access_token, torch_dtype=torch.bfloat16,
                device_map="auto",
            )

    if configs.model['fsdp']:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, token=access_token, torch_dtype=torch.bfloat16,
        )

    tokenizer = AutoTokenizer.from_pretrained(model_name, token=access_token)
    return model, tokenizer


def handle_t5_input_limit(text, tokenizer, configs):
    """Truncate long prompts from the front (line by line) so they fit the model's
    input limit, re-adding the instruction/system prompt after truncation.
    """
    max_length = 1900 if configs.overview['prediction'] == 'code' else 2000

    system_prompt = """### Instruction: You are an advanced knowledge tracing expert and coding assistant.
                       Your role is to track the learner's problem-solving history and knowledge components to assess their learning progress.

                       ### Input:
                         ### Student problem-solving history:
                       """

    system_prompt_tokens = tokenizer(system_prompt, add_special_tokens=True)
    system_prompt_length = len(system_prompt_tokens['input_ids'])

    tokens = tokenizer(text, add_special_tokens=True)
    total_length = len(tokens['input_ids'])

    if total_length > max_length:
        lines = text.splitlines()
        truncated_text = text
        while total_length > (max_length - system_prompt_length) and lines:
            lines.pop(0)
            truncated_text = "\n".join(lines)
            truncated_text = system_prompt + truncated_text
            tokens = tokenizer(truncated_text, add_special_tokens=True)
            total_length = len(tokens['input_ids'])
        if total_length > max_length:
            print("Warning: Length still exceeds max_length after truncation!")
    else:
        truncated_text = text

    return truncated_text
