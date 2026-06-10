"""
Data loading utilities for LLM Error Tracing experiments.
Handles SFT, preference data, and model checkpoint loading.
"""
import os
import sys
import numpy as np
import pandas as pd
import wandb
import math
from datasets import Dataset, concatenate_datasets

# Add parent directory to path for relative imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

try:
    from common.util import load_config
except ImportError:
    # Fallback for backward compatibility
    def load_config(path):
        import yaml
        with open(path) as f:
            return yaml.safe_load(f)

current_dir = os.path.dirname(os.path.abspath(__file__))


def get_filename(config):
    """Generate filename based on configuration options."""
    isAttempts = config['history']['attempts']['max']
    max_step = config['history']['attempts']['steps']
    isCode = config['overview']['prediction']['code']
    isError = config['overview']['content_options']['errors']
    isScore = config['overview']['content_options']['scores']
    isConcept = config['history']['questions']['concept']
    isInstruction = config['overview']['prediction_instruction']
    isRaw = config['overview']['content_options']['raw_errors']
    
    if isAttempts:
        attempts = max_step
    else:
        attempts = "all"

    filename = f"{attempts}-attempts_score-{isScore}_error-{isError}_raw-{isRaw}_code-{isCode}_concept-{isConcept}_instruction-{isInstruction}"
    return filename


def get_model_savename(configs):
    """Generate model save name based on configuration."""
    if configs['overview']['combine'] == 'Semesters':
        isCombine = True
    else: 
        isCombine = False
    
    model_cfg = configs['model'] if isinstance(configs, dict) else configs.model
    overview_cfg = configs['overview'] if isinstance(configs, dict) else configs.overview

    if model_cfg['with_PPO']:
        isTrained = "PPO"
    elif model_cfg['with_ORPO']:
        isTrained = "ORPO"
    elif model_cfg['with_DPO']:
        isTrained = "DPO"
    else:
        isTrained = "SFT"

    isQuantize = bool(model_cfg.get('quantize', False))
    fine_tuned = model_cfg.get('fine-tuned_model', False)

    if fine_tuned:
        isBaseline = False
        if overview_cfg.get('prediction') != 'code':
            isBaseline = True
    else:
        isBaseline = True

    prediction = overview_cfg.get('prediction', 'code')
    if prediction == 'code' or isinstance(prediction, dict):
        name = f"isQuantized_{isQuantize}_isComined_{isCombine}_{isTrained}_isBaseline_{isBaseline}"
    else:
        name = f"isQuantized_{isQuantize}_isComined_{isCombine}_{isTrained}_isBaseline_{isBaseline}_setTemp_{configs.get('temperature', 'none')}_input_{overview_cfg.get('summary', False)}"

    return name


def check_model_path(model_path, category, config):
    """Check if model path exists and return the path and filename."""
    name = get_model_savename(config)
    time = config['saved_time']
    checkpoint = config['checkpoint']
    temperature = config['temperature']

    # Construct the first path
    path1 = f"{model_path}/peft-training-{time}-{name}"
    save_filename = f"peft-training-{time}-{category}_prompts_{name}_temperature_{temperature}"
    # Construct the second path
    path2 = f"{path1}/{checkpoint}/"

    # Check if the first path exists
    if os.path.exists(path2):
        save_filename = f"{save_filename}_{checkpoint}"
        print(f"Found: {path2}{'*'.join('' for x in range(100))}\nSaving: {save_filename}")
        return path2, save_filename

    # If the first path doesn't exist, check the second path
    elif os.path.exists(path1):
        print(f"Found: {path1}{'*'.join('' for x in range(100))}\nSaving: {save_filename}")
        return path1, save_filename

    # If neither path exists, display an error message
    else:
        print(f"Can't find the file at either path.\n{path1}\nor {path2}")
        return None, None


def save_output(df, test_file, filename):
    """Save output DataFrame to CSV and log to wandb."""
    print("file save at", '-'.join('' for x in range(200)), filename)
    df.to_csv(filename, index=False)

    # Saving in wandb
    df_str = df.astype(str)
    table = wandb.Table(dataframe=df_str)
    wandb.log({test_file: table})


def read_data(config, filename):
    """Read SFT training data from CSV files."""
    AssID = config['overview']['assignment']
    semester = config['overview']['season']

    if config['overview']['summary']:
        directory_path = f"../dataset/{semester}/"
    else:
        directory_path = os.path.join(f"../dataset/prompt/{semester}/{AssID}/", config['overview']['prediction'])
   
    assignments = [439, 487, 492, 494, 502]
    num_assignments = config['overview']['num_assignments']
    filter_assignment = assignments[num_assignments - 1]

    if not config['model']['train'] and not config['dataset']['generate_preference']:
        filter_assignment = 502  # always use the last assignment for inference

    if config['overview']['prediction'] == "code":
        file = f"../dataset/{semester}/{AssID}/Code/{filename}_{filter_assignment}_isKC_{config['history']['summary']['kc']}_isError_{config['history']['summary']['error']}_{config['overview']['summary']}_prompts.csv"
    elif config['overview']['prediction'] == "error":
        file = f"../dataset/{semester}/{AssID}/Error/{filename}_{filter_assignment}_isKC_{config['history']['summary']['kc']}_isError_{config['history']['summary']['error']}_{config['overview']['summary']}_prompts.csv"
    elif config['overview']['prediction'] == "correctness":
        file = f"../dataset/{semester}/{AssID}/Correctness/{filename}_{filter_assignment}_isKC_{config['history']['summary']['kc']}_isError_{config['history']['summary']['error']}_{config['overview']['summary']}_prompts.csv"
    
    if config['model']['cold_start'] == "problem" and filename == "test":
        file = file.replace('.csv', '_problem.csv')
        print("Cold start with problem ID, reading from the following file ===", file)
    
    print("reading from the following file ===", file)

    # loading the dataset
    df = pd.read_csv(os.path.join(current_dir, file))

    saving_path_partI = get_model_savename(config)
    saving_csv_file = f"{saving_path_partI}.csv"
    print("the shape of the dataset is before filter", df.shape)
    
    if config['overview']['generalisation']:
        filter_file = os.path.join(current_dir, f"../dataset/{semester}/439/{filename}_filtered.csv")
        filter_df = pd.read_csv(filter_file)
        if not config['model']['cold_start'] == "problem":
            df = df[df['user_id'].isin(filter_df['subject_id'])]
        print("the shape of the dataset is after filter", df.shape, "reading from the following file ===", filter_file)
    
    return Dataset.from_pandas(df), saving_csv_file


def read_preference_data(config):
    """Read preference data for DPO/ORPO training."""
    if config['overview']['combine'] == 'Semesters':
        AssID = config['overview']['assignment']
        filename_train = f"../dataset/Fall/439/Code/combined_{AssID}_preference_train.csv"
        train = pd.read_csv(os.path.join(current_dir, filename_train))
        filename_val = f"../dataset/Fall/439/Code/combined_{AssID}_preference_val.csv"
        val = pd.read_csv(os.path.join(current_dir, filename_val))
        csv_file_path = get_model_savename(config)
        print("new file name", csv_file_path)
        print("reading from the following file ===", filename_train, filename_val)
        print(f"the shape of the dataset is before filter train: {train.shape}, val: {val.shape}")
        return Dataset.from_pandas(train), Dataset.from_pandas(val), csv_file_path
    else:
        data, csv_file = read_data(config, "preference_fall")
        csv_file_path = f"{csv_file}_preference_fall"
        print(f"data:{data}\n file:{csv_file}")
        dataset = data.train_test_split(test_size=0.2, seed=config.seed)
        print(dataset)
        print("new file name", csv_file_path)    
        return dataset['train'], dataset['test'], csv_file_path


def read_sft_data(config):
    """Read SFT training data with optional multi-semester combination."""
    combine = config['overview']['combine']
    season_list = ['Fall', 'Spring']
    assignments_list = [439, 487, 492, 494, 502]
    number_of_assignemnts = config['overview']['num_assignments']
    assignment = config['overview']['assignment']
    
    # Helper to read datasets for a given season and assignment
    def read_all_splits(season, assignment):
        config['overview']['season'] = season
        config['overview']['assignment'] = assignment
        ds_train, _ = read_data(config, "train")
        ds_val, _ = read_data(config, "val")
        ds_test, _ = read_data(config, "test")
        return ds_train, ds_val, ds_test

    if config['overview']['generalisation']: 
        if combine == 'Semesters':
            trains, vals, tests = [], [], []
            csv_file_parts = []
            assignment_save = assignments_list[number_of_assignemnts - 1]
            for season in season_list:
                ds_train, ds_val, ds_test = read_all_splits(season, assignment)
                # Handle 'grade' column for train, val, test
                datasets = [ds_train, ds_val, ds_test]
                for i, ds in enumerate(datasets):
                    df = ds.to_pandas()
                    if 'grade' in df.columns:
                        df['grade'] = pd.to_numeric(df['grade'], errors='coerce').fillna(0.0)
                        df['grade'] = df['grade'].astype(str)  # Ensure grade is string type
                    datasets[i] = Dataset.from_pandas(df)
                ds_train, ds_val, ds_test = datasets  # Unpack back to variables

                trains.append(ds_train)
                vals.append(ds_val)
                tests.append(ds_test)
                csv_file_parts.append(f"{season}_{assignment_save}")

            # Combine Spring+Fall for each assignment
            all_trains = concatenate_datasets(trains)
            all_vals = concatenate_datasets(vals)
            all_tests = concatenate_datasets(tests)
            csv_file_path = f"combined_{'_'.join(csv_file_parts)}.csv"
            if config.dataset['generate_preference']:
                csv_file_path = csv_file_path.replace('.csv', '_preference.csv')
            print(f"The number of examples in the dataset train: {len(all_trains)}, val: {len(all_vals)}, test: {len(all_tests)}")
            print("New file name:", csv_file_path)    

            return all_trains, all_vals, all_tests, csv_file_path 

    # Default: single assignment, single season
    ds_test_1, csv_file = read_data(config, "test")
    ds_val_1, _ = read_data(config, "val")
    ds_train_1, _ = read_data(config, "train")
    print(f"The number of examples in the dataset train: {len(ds_train_1)}, val: {len(ds_val_1)}, test: {len(ds_test_1)}")
    return ds_train_1, ds_val_1, ds_test_1, csv_file
