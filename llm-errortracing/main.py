"""
Training / inference orchestration entry point for LLM Error Tracing.

Compared with the original LLMs-ErrorTracing/src/main.py, module-level side
effects (wandb login, CUDA cache clearing, GPU probing, env-var mutation) have
been moved into functions so the module can be imported (and unit-tested)
without a GPU or a Hugging Face login. Behaviour when run as a script is
unchanged.
"""
import os
import sys
import csv
import subprocess
from datetime import datetime

# --- Make sibling modules / packages importable (package dir has a hyphen) ---
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (_THIS_DIR,
           os.path.abspath(os.path.join(_THIS_DIR, '..')),
           os.path.abspath(os.path.join(_THIS_DIR, '..', '..'))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

current_dir = _THIS_DIR

import numpy as np
np.float_ = np.float64
import pandas as pd
import wandb
import torch
from transformers import BitsAndBytesConfig, AutoModelWithLMHead
from peft import AutoPeftModelForCausalLM, PeftModel
from datasets import Dataset, load_dataset, concatenate_datasets
from unsloth import FastLanguageModel
from huggingface_hub import login

# Shared utilities (fall back to original src util during incremental migration)
try:
    from common.util import (
        set_random_seed, get_project_name, load_tokenizer,
        load_model_and_tokenizer, load_config, get_model_name,
    )
except ImportError:
    from util import (
        set_random_seed, get_project_name, load_tokenizer,
        load_model_and_tokenizer, load_config, get_model_name,
    )

from data_loader import (
    read_sft_data, read_preference_data, check_model_path,
    save_output, get_model_savename,
)
from model import (
    generate_code, update_error_count, get_error_report, generate_all_steps,
    generate_error_all_steps, extract_generated_output, extract_code_llama3,
    extract_stracoder_code, second_extract_code,
)
from evaluation import (
    performance_granular_error, performance_granular_correctness,
    process_problem_cold_start, process_student_cold_start,
)
from train import (
    sft_trainer, ppo_trainer, orpo_trainer, dpo_trainer,
    seq2seq_trainer, multilabel_trainer,
)


def _lazy_data_processor():
    """Lazy import of data_processor (heavy; only needed for actual runs)."""
    from data_processor import process_dataset, perform_dataset_disitribution
    return process_dataset, perform_dataset_disitribution


def _lazy_dkt_main():
    """Lazy import of dkt_main (only needed for the two-step prediction path)."""
    from dkt_main import (
        get_dkt_pass_fail, get_two_step_predictions_with_error,
        get_two_step_predictions_with_code,
    )
    return (get_dkt_pass_fail, get_two_step_predictions_with_error,
            get_two_step_predictions_with_code)


def get_gpu_info():
    try:
        result = subprocess.run(['nvidia-smi'], stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True)
        return result.stdout
    except FileNotFoundError:
        return ("nvidia-smi command not found. Ensure that the NVIDIA drivers "
                "are installed and `nvidia-smi` is in your PATH.")


def setup_environment():
    """Side effects that must run before training/inference (not at import)."""
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    wandb.login()
    torch.cuda.empty_cache()
    print(torch.version.cuda)
    print(get_gpu_info())


def main(configs, output_path, model_path, result_path, model_details, error_df, question_df):
    config = configs  # the original code referenced a module global `config`;
                      # bind it to the passed-in configs for correctness.
    process_dataset, perform_dataset_disitribution = _lazy_data_processor()

    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    set_random_seed(configs.seed)
    model_name = model_details[0]
    training_type = model_details[1]
    # Authenticate with Hugging Face
    login(token=configs.model['access_token'])
    print(f"CUDA version: {'-'* 20} {torch.version.cuda}")
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )

    project_name = get_project_name(config)
    if config.model['fsdp']:
        device_map = "FSDP"
    else:
        device_map = "auto"

    if torch.cuda.is_available():
        os.environ["CUDA_VISIBLE_DEVICES"] = '0'
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    print(f"Device: {'-'*40}", device)

    run = wandb.init(
        project=project_name,
        config={
            "filename": now,
            "model": model_name,
            "trainedType": training_type,
            "checkpoint": configs['checkpoint'],
            "saved_time": configs['saved_time'],
            "AssID": configs.overview['assignment'],
            "NumOfAss": configs.overview['num_assignments'],
            "Semester": configs.overview['season'],
            "Combined": configs.overview['combine'],
            "Prediction": configs.overview['prediction'],
            "Summary": configs.overview['summary'],
            "all_steps": config.inference['all_steps'],
            "two-step": config.inference['two-step-prediction'],
            "generate": config.inference['generate'],
            "extract": config.inference['extract'],
            "report": config.inference['error_report'],
            "evaluate": config.inference['evaluate'],
            "IsError": configs.history['summary']['error'],
            "IsKC": configs.history['summary']['kc'],
            "train": configs.model['train'],
            "fine_tune": configs.model['fine-tuned_model'],
            "max_output_tokens": configs.max_output_tokens,
            "max_seq_length": configs.max_seq_length,
            "temperature": configs.temperature,
            "top-k": configs.k,
            "lr": float(configs.lr),
            "device_map": device_map,
        },
    )

    assignment_list = [439, 487, 492, 494, 502]
    # Select the training dataset for SFT, PPO or DPO
    if configs.dataset['preference']:
        train_dataset, val_dataset, train_file = read_preference_data(configs)
    else:
        train_dataset, val_dataset, test_dataset, test_file = read_sft_data(configs)

    if configs.inference['EDA']:
        tokenizer = load_tokenizer(configs)
        perform_dataset_disitribution(test_dataset, train_dataset, error_df, tokenizer, result_path, configs)
        return

    if configs.inference['OKT']:
        df = test_dataset.to_pandas()
        data_path = f"../model/OKT/{configs.saved_time}/codeWorkout.csv"
        result_path = f"../result/OKT/"
        okt_df = pd.read_csv(data_path)
        df['generated_code'] = okt_df['GeneratedCode']
        df['code'] = okt_df['GeneratedCode']
        filename = os.path.join(result_path, test_file)
        save_output(df, test_file, filename)

    if not configs.model['train']:
        prompt_type = config.overview['summary']
        # Select the dataset for inference
        if configs.dataset['preference']:
            test_dataset = train_dataset  # setII
            print(test_dataset)
            dataset_category = "train"
            print("generating the preference dataset for the training of the DPOs")
        else:
            dataset_category = "test"

        if configs.model['fine-tuned_model'] or configs.model['with_PPO'] or configs.model['with_DPO']:
            print("inference with a fine-tuned model", configs.model['name'])
            model_path, test_file = check_model_path(model_path, dataset_category, configs)
            model, tokenizer = load_model_and_tokenizer(configs, quantization_config, model_path)

            if configs.model['unsloth']:
                FastLanguageModel.for_inference(model)
            else:
                model.config.use_cache = False
                model = PeftModel.from_pretrained(model, model_path, is_trainable=False)
                model = model.merge_and_unload()
        elif not configs.model['fine-tuned_model'] and configs.inference['generate']:
            print("inference without fine-tuned model", configs.model['name'])
            model, tokenizer = load_model_and_tokenizer(configs, quantization_config, model_path)
            test_file = test_file.replace('.csv', f'_{prompt_type}.csv')
            if configs.model['unsloth']:
                FastLanguageModel.for_inference(model)
        else:
            print("inference without fine-tuned model", configs.model['name'])
            test_file = test_file.replace('.csv', f'_{prompt_type}.csv')

        filename = os.path.join(result_path, test_file)
        print("the filename is *****************************", filename)

        if config.dataset['generate_preference']:
            print("Generating the preference dataset with train and val sets-----------")
            categories = ['train']
            number_of_ass = config.overview['num_assignments']
            assid = assignment_list[number_of_ass - 1]
            file_exists = f'/storage/crtai-fast/crtai3/mshaka/LLMs-ErrorTracing/result/general/Mistral_code_{number_of_ass}'

            for category in categories:
                filename_with_category = filename.replace('.csv', f'_{category}.csv')
                if category == 'train':
                    data = train_dataset
                    file_exists_2 = f'combined_Fall_{assid}_Spring_{assid}_preference_code_train_partial.csv'
                elif category == 'val':
                    data = val_dataset
                    file_exists_2 = f'combined_Fall_{assid}_Spring_{assid}_preference_code_val_partial.csv'

                file_that_exists = os.path.join(file_exists, file_exists_2)
                print("File exists:", file_that_exists)
                existing_df = pd.read_csv(file_that_exists)

                start_index = len(existing_df)
                print("Start index:", start_index)
                test_dataset = process_dataset(data, tokenizer, error_df, config)

                print("the dataset now___________", test_dataset, test_dataset[2])
                partial_save_file = filename_with_category.replace('.csv', f'_partial_{start_index}.csv')
                fieldnames = ['generated_code', 'token_size', 'code', 'error_list', 'error_count', 'error_class']

                print("the partial save file is ", partial_save_file)
                with open(partial_save_file, 'w', newline='') as f:
                    writer = None
                    for idx in range(start_index + 5, len(test_dataset)):
                        print("processing row ---", idx)
                        row = test_dataset[idx]
                        result = generate_all_steps(row, model, tokenizer, configs, error_df, question_df)
                        combined_row = {**row, **{k: result.get(k) for k in fieldnames}}
                        if writer is None:
                            all_fieldnames = list(combined_row.keys())
                            writer = csv.DictWriter(f, fieldnames=all_fieldnames)
                            writer.writeheader()
                        writer.writerow(combined_row)
                        f.flush()
                        if idx % 100 == 0:
                            print(f"Saved {idx+1} rows to {partial_save_file}")
            return

        if config.model['cold_start'] == 'problem':
            id = config.model['cold_start_assignment']
            if 'checkpoint' in filename and not filename.endswith('.csv'):
                filename = f"{filename}.csv"
            filename = filename.replace('.csv', f'_problem_{id}.csv')
            print("Cold start with problem ID, saving to the following file ===", filename)

        if config.inference['generate']:
            test_dataset_copy = test_dataset
            test_dataset = process_dataset(test_dataset, tokenizer, error_df, config)
            print("the dataset now___________", test_dataset, test_dataset[2])
            generated_codes = test_dataset.map(lambda row: generate_code(row, model, tokenizer, configs, error_df))
            codes_df = generated_codes.to_pandas()
            print(codes_df.columns.tolist())

            output_df = pd.concat([test_dataset.to_pandas(), codes_df[['generated_code', 'token_size']]], axis=1)
            print("the test_dataset", output_df.shape)

            while output_df['generated_code'].isna().any():
                for idx, row in output_df.iterrows():
                    if pd.isna(row['generated_code']):
                        print("------------I am generating again the code-------------")
                        code = generate_code(row, model, tokenizer, configs, error_df)
                        output_df.at[idx, 'generated_code'] = code

            save_output(output_df, test_file, filename)

        if config.inference['extract']:
            test_df = pd.read_csv(filename)
            print("Extraction stage with columns", filename, test_df.columns.tolist())
            if model_name == 'Llama-3' and configs.model['fine-tuned_model']:
                extracted_codes = test_df.apply(lambda row: extract_code_llama3(row, question_df), axis=1)
            elif model_name == 'StarCoder':
                extracted_codes = test_df.apply(lambda row: extract_stracoder_code(row, question_df), axis=1)
            else:
                extracted_codes = test_df.apply(lambda row: extract_generated_output(config, row, question_df), axis=1)

            codes_df = extracted_codes.to_frame(name='code')
            if 'code' in test_df.columns:
                test_df = test_df.drop(columns=['code'])
                print("removed the code column in a previous saved version of extraction")

            test_df = pd.concat([test_df, codes_df['code']], axis=1)

            df = test_df
            initial_count = len(df)
            df_cleaned = df[df['code'].notna()]
            final_count = len(df_cleaned)
            rows_removed = initial_count - final_count
            print("test data frame shape after extract code ********", df_cleaned.shape, "removed rows are:", rows_removed)

            save_output(df_cleaned, test_file, filename)

        if config.inference['error_report']:
            test_df = pd.read_csv(filename)
            print("reading from the file", filename)

            columns_to_drop = ["error_list", "error_count", "error_class"]
            for column in columns_to_drop:
                if column in test_df.columns:
                    test_df = test_df.drop(columns=[column])

            test_df[["error_list", "error_count", "error_class"]] = test_df.apply(
                lambda row: get_error_report(config, row, question_df, error_df), axis=1)

            test_df = update_error_count(test_df, model, tokenizer, config, error_df, question_df)
            print("test data frame shape after extract error report ********", test_df.shape)
            save_output(test_df, test_file, filename)

        if config.inference['evaluate']:
            df = pd.read_csv(filename)
            print("reading from the file", filename)
            print("------------------")

            if config.overview['prediction'] == 'code':
                empty_rows_count = df['error_class'].isna().sum()
                print(f'The number of empty rows in the column "error_class" is: {empty_rows_count}')

                if (model_name == 'CodeLlama-7b' or model_name == 'Mistral') and config.model['fine-tuned_model']:
                    for idx, row in df.iterrows():
                        if pd.isna(row['error_class']):
                            changed, code = second_extract_code(row['code'])
                            if changed:
                                df.at[idx, 'code'] = code
                                error_message = get_error_report(config, row, question_df, error_df)
                                df.at[idx, 'error_list'] = error_message['error_list']
                                df.at[idx, 'error_count'] = error_message['error_count']
                                df.at[idx, 'error_class'] = error_message['error_class']

                save_output(df, test_file, filename)
                df = pd.read_csv(filename)

            problem_to_assignment = dict(zip(question_df['ProblemID'], question_df['AssignmentID']))
            df['assignment_id'] = df['problem_id'].map(problem_to_assignment)
            print(f"Evaluating dataframe, shape: {df.shape}, {df.columns.tolist()}")

            assignment_list = [439, 487, 492, 494, 502]
            if config.model['cold_start'] == 'problem':
                assignment_id = config.model['cold_start_assignment']
                print(f"{'-'*15} Cold start evaluation for problem in: {assignment_id}")
                process_problem_cold_start(df, error_df, result_path, configs, assignment_id)
            elif config.model['cold_start'] == 'student':
                assignment_id = assignment_list[config.overview['num_assignments'] - 1]
                print(f"{'-'*15} Cold start evaluation for student using base model trained on : {assignment_id}")
                filename = f"{assignment_id}_{prompt_type}"
                process_student_cold_start(df, error_df, filename, configs)
            elif config.model['cold_start'] == 'both':
                for ass_id in assignment_list:
                    df_ass = df[df['assignment_id'] == ass_id].copy()
                    print(f"Evaluating assignment {ass_id}, shape: {df_ass.shape}")
                    if config.overview['prediction'] == 'correctness':
                        performance_granular_correctness(df, error_df, result_path, configs, ass_id)
                    else:
                        reward_df = performance_granular_error(df_ass, error_df, result_path, configs, ass_id)
                        filename_with_assignment = filename.replace('.csv', f'_assignment_{ass_id}_{prompt_type}.csv')
                        save_output(reward_df, test_file, filename_with_assignment)

                overall_reward_df = performance_granular_error(df, error_df, result_path, configs, "all")
                save_output(overall_reward_df, test_file, filename.replace('.csv', f'_overall_results_{prompt_type}.csv'))

        if config.inference['two-step-prediction']:
            (_get_dkt_pass_fail, get_two_step_predictions_with_error,
             get_two_step_predictions_with_code) = _lazy_dkt_main()
            model, tokenizer = load_model_and_tokenizer(configs, quantization_config, model_path)

            def extract_pass_fail_list(df_llm):
                result = []
                for val in df_llm['target_correctness']:
                    if val == "['pass']":
                        result.append(1)
                    elif val == "['fail']":
                        result.append(0)
                return result

            if configs.model['fine-tuned_model']:
                model.config.use_cache = False
                model = PeftModel.from_pretrained(model, model_path, is_trainable=False)
                model = model.merge_and_unload()

            filename_two_steps_ii = f"{filename}_two_steps"
            print("the filename for two steps", filename_two_steps_ii)
            if os.path.exists(filename_two_steps_ii):
                filename = filename_two_steps_ii
                print("reading from", filename)
                df_llm = pd.read_csv(filename)
                test_file = filename
            else:
                filename = f"{filename}"
                print("reading from", filename)
                df_llm = pd.read_csv(filename)
                filename = f"{filename}_two_steps"
                test_file = f"{test_file}_two_steps"

            if config.overview['prediction'] == 'code':
                dkt_gt = extract_pass_fail_list(df_llm)
                print("the length of dkt_gt", len(dkt_gt))
                df_llms = get_two_step_predictions_with_code(dkt_gt, df_llm, df_llm, model, filename, tokenizer, configs, error_df, question_df)
                assignment_list = [439, 487, 492, 494, 502]
                df = df_llms.copy()
                problem_to_assignment = dict(zip(question_df['ProblemID'], question_df['AssignmentID']))
                df['assignment_id'] = df['problem_id'].map(problem_to_assignment)
                print(f"Evaluating dataframe, shape: {df.shape}, {df.columns.tolist()}")

                _evaluate_two_step(config, df, error_df, result_path, configs, prompt_type,
                                   assignment_list, filename, test_file)
            else:
                dkt_gt = extract_pass_fail_list(df_llm)
                print("the length of dkt_gt", len(dkt_gt))
                df_llms = get_two_step_predictions_with_error(dkt_gt, df_llm, model, tokenizer, configs, filename, error_df, question_df)
                assignment_list = [439, 487, 492, 494, 502]
                df = df_llms.copy()
                problem_to_assignment = dict(zip(question_df['ProblemID'], question_df['AssignmentID']))
                df['assignment_id'] = df['problem_id'].map(problem_to_assignment)
                print(f"Evaluating dataframe, shape: {df.shape}, {df.columns.tolist()}")

                _evaluate_two_step(config, df, error_df, result_path, configs, prompt_type,
                                   assignment_list, filename, test_file)

    elif configs.model['train']:
        name = get_model_savename(config)
        model, tokenizer = load_model_and_tokenizer(configs, quantization_config, model_path)
        model.config.use_cache = False

        sft_model_path = model_path
        model_path = f"{model_path}/peft-training-{str(now)}-{name}"
        print("fine-tuning the model")
        print("model will be saved here: ", model_path)

        train_dataset = process_dataset(train_dataset, tokenizer, error_df, config)
        val_dataset = process_dataset(val_dataset, tokenizer, error_df, config)
        epochs = configs['epochs']

        if epochs == 1:
            print("Epochs == 1: concatenating train and val datasets into a single training set.")
            train_dataset = concatenate_datasets([train_dataset, val_dataset])

        print("printing processed training snd val dataset ... ", train_dataset, val_dataset)
        if "codet5" not in configs.model['name'] and not configs.model['with_Multi']:
            print("sample data", train_dataset[0]['text'])
        else:
            print("input_ids:", train_dataset[0]['input_ids'])
            print("labels:", train_dataset[0]['labels'])
        if config.model['with_PPO']:
            ppo_trainer(config, train_dataset, val_dataset, model_name, model, sft_model_path, tokenizer, error_df, question_df, model_path)
        elif config.model['with_ORPO']:
            orpo_trainer(config, train_dataset, val_dataset, model, tokenizer, model_path)
        elif config.model['with_DPO']:
            dpo_trainer(config, train_dataset, val_dataset, model, sft_model_path, tokenizer, model_path)
        elif config.model['with_Multi']:
            train_dataset = train_dataset.with_format('torch')
            val_dataset = val_dataset.with_format('torch')
            multilabel_trainer(config, train_dataset, val_dataset, model, tokenizer, model_path)
        elif "codet5" in config.model['name']:
            seq2seq_trainer(config, train_dataset, val_dataset, model, tokenizer, model_path)
        else:
            sft_trainer(config, train_dataset, val_dataset, model, tokenizer, model_path)


def _evaluate_two_step(config, df, error_df, result_path, configs, prompt_type,
                       assignment_list, filename, test_file):
    """Shared cold-start evaluation branch for the two-step prediction path.

    Extracted to remove the large duplicated block that existed in the original
    code/error branches of the two-step section.
    """
    if config.model['cold_start'] == 'problem':
        assignment_id = config.model['cold_start_assignment']
        print(f"{'-'*15} Cold start evaluation for problem: {assignment_id}")
        process_problem_cold_start(df, error_df, result_path, configs, assignment_id)
    elif config.model['cold_start'] == 'student':
        assignment_id = assignment_list[config.overview['num_assignments'] - 1]
        print(f"{'-'*15} Cold start evaluation for student using base model trained on : {assignment_id}")
        filename = f"{assignment_id}_{prompt_type}"
        process_student_cold_start(df, error_df, filename, configs)
    elif config.model['cold_start'] == 'both':
        for ass_id in assignment_list:
            df_ass = df[df['assignment_id'] == ass_id].copy()
            print(f"Evaluating assignment {ass_id}, shape: {df_ass.shape}")
            if config.overview['prediction'] == 'correctness':
                performance_granular_correctness(df, error_df, result_path, configs, ass_id)
            else:
                reward_df = performance_granular_error(df_ass, error_df, result_path, configs, ass_id)
                filename_with_assignment = filename.replace('.csv', f'_assignment_{ass_id}_{prompt_type}.csv')
                save_output(reward_df, test_file, filename_with_assignment)

        overall_reward_df = performance_granular_error(df, error_df, result_path, configs, "all")
        save_output(overall_reward_df, test_file, filename.replace('.csv', f'_overall_results_{prompt_type}.csv'))


def _resolve_paths(config, model_name, semester, AssID, number_of_assignemnts):
    """Compute output/model/result directories from config (testable, pure)."""
    prediction = config['overview']['prediction']
    if model_name == "GPT-2":
        output_path = "../dataset/output/OKT/"
        model_path = "../model/OKT/"
        result_path = "../result/OKT/"
    elif config['overview']['generalisation']:
        output_path = os.path.join(current_dir, f"../dataset/output/general/{model_name}_{prediction}_{number_of_assignemnts}")
        model_path = os.path.join(current_dir, f"../model/general/{model_name}_{prediction}_{number_of_assignemnts}")
        result_path = os.path.join(current_dir, f"../result/general/{model_name}_{prediction}_{number_of_assignemnts}")
    else:
        output_path = os.path.join(current_dir, f"../dataset/output/{model_name}/{semester}/{AssID}/{prediction}")
        model_path = os.path.join(current_dir, f"../model/{model_name}/{semester}/{AssID}/{prediction}")
        result_path = os.path.join(current_dir, f"../result/{model_name}/{semester}/{AssID}/{prediction}")
    return output_path, model_path, result_path


if __name__ == '__main__':
    setup_environment()

    config_path = os.path.join(current_dir, 'config.yaml')
    config = load_config(config_path)
    AssID = config['overview']['assignment']
    semester = config['overview']['season']

    error_path = os.path.join(current_dir, f'../dataset/{semester}/{AssID}/error_indices.csv')
    code_path = os.path.join(current_dir, f'../dataset/{semester}/CodeStates.csv')
    question_path = os.path.join(current_dir, f'../dataset/prompt_concept.csv')

    error_df = pd.read_csv(error_path)
    question_df = pd.read_csv(question_path)
    if not config['overview']['generalisation']:
        question_df = question_df[question_df['AssignmentID'] == AssID]
    if not config.inference['OKT']:
        question_df['ProblemID'] = range(len(question_df))
    print("question_df", question_df)

    model_name, trained_type = get_model_name(config)
    number_of_assignemnts = config['overview']['num_assignments']

    output_path, model_path, result_path = _resolve_paths(
        config, model_name, semester, AssID, number_of_assignemnts)

    if config['overview']['summary'] == 'code':
        max_output_tokens = 200
    else:
        max_output_tokens = 15
    print(f"------------the maximum output is set to------------ {max_output_tokens}")

    for _path in (output_path, model_path, result_path):
        if _path:
            os.makedirs(_path, exist_ok=True)

    main(config, output_path, model_path, result_path, [model_name, trained_type], error_df, question_df)
