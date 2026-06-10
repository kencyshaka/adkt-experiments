"""
Model code generation and error extraction for LLM Error Tracing.
Handles multiple model types (causal, seq2seq, multilabel) and extraction strategies.
"""
import sys
import os
import torch
import ast 
import re
import math
import pandas as pd 
import wandb

# Lazy imports for heavy dependencies
def get_evaluation_functions():
    """Lazy import evaluation functions to reduce startup time."""
    try:
        from evaluation import get_error_reward, get_codebleu_reward
        return get_error_reward, get_codebleu_reward
    except ImportError:
        # Return dummy functions if evaluation not available
        def dummy(*args, **kwargs):
            return 0.0
        return dummy, dummy

def get_util_functions():
    """Lazy import util functions to reduce startup time."""
    try:
        from common.util import (
            handle_t5_input_limit, run_java_code_and_get_report,
            extract_generated_errors, extract_error_from_code,
            get_errorID, get_question_details
        )
    except ImportError:
        # Fallback imports for backward compatibility
        from util import (
            handle_t5_input_limit, run_java_code_and_get_report,
            extract_generated_errors, extract_error_from_code,
            get_errorID, get_question_details
        )
    return (handle_t5_input_limit, run_java_code_and_get_report,
            extract_generated_errors, extract_error_from_code,
            get_errorID, get_question_details)

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

# Resolve get_question_details at module load time with fallback
try:
    from common.util import get_question_details
except ImportError:
    try:
        from util import get_question_details
    except ImportError:
        def get_question_details(df, question_id):
            filtered = df[df.iloc[:, 0].astype(str) == str(question_id)]
            if filtered.empty:
                return None, [], "", []
            return None, [], filtered.iloc[0, 1], []


def generate_all_steps(example, model, tokenizer, configs, error_df, question_df):
    """Generate code with multiple steps: generation, extraction, error detection, and scoring."""
    get_error_reward, get_codebleu_reward = get_evaluation_functions()
    
    if not configs.model['with_PPO']: 
        if configs.dataset['generate_preference']:
            max_retries = 5
            base_temperature = float(configs.temperature)
            base_top_k = int(configs.k)
            base_top_p = float(configs.p)
            similarity = float(configs.similarity)
            for attempt in range(max_retries):
                # Generate code with increasing diversity
                row = generate_code(
                    example, model, tokenizer, configs, error_df,
                    temperature=min(base_temperature + 0.2 * attempt, 2.0),
                    top_k=max(base_top_k - 5 * attempt, 1),
                    top_p=max(base_top_p - 0.1 * attempt, 0.1)
                )
                example['generated_code'] = row['generated_code']
                example['input_ids'] = row['input_ids']
                example['token_size'] = row['token_size']
                example['output_ids'] = row['output_ids']

                # Extract errors for the generated code
                example['code'] = extract_code(example, question_df)
                print(f"Generated Code: {example['code']}")
                msg = get_error_report(configs, example, question_df, error_df)
                example['error_list'] = msg['error_list']
                example['error_count'] = msg['error_count']
                example['error_class'] = msg['error_class']

                # Check if error_class is empty, None, or NaN
                if not example['error_class'] or pd.isna(example['error_class']):
                    print("error_class is empty, skipping reward and moving to next example.")
                    error_score = 0
                    codebleu_score = 0
                else:
                    # Now compute error and codebleu scores
                    error_score = get_error_reward(example, example['target_errors'], error_df, configs)
                    codebleu_score, _ = get_codebleu_reward(example, example['target_code'])
                print(f"Error Score: {error_score}, CodeBLEU Score: {codebleu_score}")
                if isinstance(error_score, tuple):
                    error_score = error_score[0]
                score = error_score + codebleu_score
                print(f"Attempt {attempt+1}: temp={min(base_temperature + 0.2 * attempt, 2.0)}, top_k={max(base_top_k - 5 * attempt, 1)}, top_p={max(base_top_p - 0.1 * attempt, 0.1)}, error_score={error_score}, codebleu_score={codebleu_score}, combined={score}")
                if (score < similarity) or error_score < 0.4 or codebleu_score < 0.4: 
                    break  # Accept this generation
                else:
                    print(f"Score >= {similarity}, retrying generation (attempt {attempt+1})")
                    continue  # Retry
            # If after retries the score is still not acceptable, start removing last 3 lines
            if (score >= similarity) and (error_score >= 0.4) and (codebleu_score >= 0.4):
                print("Starting line removal process...")
                code_lines = example['code'].split('\n')
                while score >= similarity and len(code_lines) > 3:
                    code_lines = code_lines[:-3]
                    example['code'] = '\n'.join(code_lines)
                    print(f"Trying with code ({len(code_lines)} lines)")
                    msg = get_error_report(configs, example, question_df, error_df)
                    example['error_list'] = msg['error_list']
                    example['error_count'] = msg['error_count']
                    example['error_class'] = msg['error_class']
                    if not example['error_class'] or pd.isna(example['error_class']):
                        error_score = 0
                        codebleu_score = 0
                    else:
                        error_score = get_error_reward(example, example['target_errors'], error_df, configs)
                        codebleu_score, _ = get_codebleu_reward(example, example['target_code'])
                    if isinstance(error_score, tuple):
                        error_score = error_score[0]
                    score = error_score + codebleu_score
                    print(f"After removal: error_score={error_score}, codebleu_score={codebleu_score}, combined={score}")
                    if (score < similarity) or error_score < 0.4 or codebleu_score < 0.4:
                        print("Accepted after line removal.")
                        break        
        else:
            row = generate_code(example, model, tokenizer, configs, error_df)
            example['generated_code'] = row['generated_code']
            example['code'] = extract_code(example, question_df)
    else:
        example['code'] = extract_code_ppo(example)
   
    if configs.reward_error:
        msg = get_error_report(configs, example, question_df, error_df)
        example['error_list'] = msg['error_list']
        example['error_count'] = msg['error_count']
        example['error_class'] = msg['error_class'] 
    
        if pd.isna(example['error_class']):
            print(f"the error_class is empty and this is the details {example} ")
            msg = get_error_report(configs, example, question_df, error_df)
            example['error_list'] = msg['error_list']
            example['error_count'] = msg['error_count']
            example['error_class'] = msg['error_class']
    else:
        example['error_class'] = None

    return example


def generate_code(example, model, tokenizer, configs, error_df, temperature=None, top_k=None, top_p=None):
    """Generate code from input using the specified model."""
    handle_t5_input_limit, _, _, _, _, _ = get_util_functions()

    if "codet5" in configs.model['name']: 
        truncated_text = handle_t5_input_limit(example['text'], tokenizer, configs)        
        inputs = tokenizer(truncated_text, return_tensors="pt").to(DEVICE)
        inputs['decoder_input_ids'] = inputs['input_ids'].clone()
        print("Input IDs shape:", inputs['input_ids'].shape)
        print("Decoder Input IDs shape:", inputs['decoder_input_ids'].shape)
    else:
        inputs = tokenizer(example['text'], return_tensors="pt").to(DEVICE)
    
    inputs_length = len(inputs["input_ids"][0])
    print("inputs_length", inputs_length)
    
    if configs.model['with_Multi']:
        # Multilabel classification
        model.eval()
        with torch.no_grad():
            outputs = model(**inputs)
        
        logits = outputs.logits
        probabilities = torch.softmax(logits, dim=-1)
        predicted_labels = torch.argmax(probabilities, dim=-1)
        threshold = 0.1
        above_threshold = (probabilities > threshold).nonzero()
        label_indices_above_threshold = above_threshold[:, 1]  
        print("code****************", probabilities, predicted_labels, label_indices_above_threshold)

        return {
            "generated_code": probabilities,
            "input_ids": inputs["input_ids"][0],
            "token_size": inputs_length,
            "output_ids": logits,
            "error_class": label_indices_above_threshold
        }
    
    else:
        with torch.inference_mode():
            gen_kwargs = {
                "do_sample": temperature is not None,
                "max_new_tokens": int(configs.max_output_tokens),
            }
            if temperature is not None:
                gen_kwargs["temperature"] = temperature
            if top_k is not None:
                gen_kwargs["top_k"] = top_k
            if top_p is not None:
                gen_kwargs["top_p"] = top_p
            print("gen_kwargs ------:", gen_kwargs)
            outputs = model.generate(**inputs, **gen_kwargs)
            
        code = tokenizer.decode(outputs.squeeze()[inputs_length:], skip_special_tokens=True)
        print("code****************", code)
        
        return {
            "generated_code": code,
            "input_ids": inputs["input_ids"][0],
            "token_size": inputs_length,
            "output_ids": outputs.squeeze()[inputs_length:]
        }


def generate_error_all_steps(example, model, tokenizer, configs, error_df, question_df):
    """Generate and extract errors for a single example."""
    generated_error = generate_code(example, model, tokenizer, configs, error_df)
    errors = {'code': extract_generated_output(configs, generated_error, question_df)}
    extracted = get_error_report(configs, errors, question_df, error_df)
    return extracted


def update_error_count(test_df, model, tokenizer, configs, error_df, question_df):
    """Update error count for rows where prediction failed (-1 values)."""
    if not (test_df['error_count'] == -1).any():
        print("No '-1' values found in error_count. Skipping update.")
        return test_df

    print("Updating error_count values...")

    for index, row in test_df.iterrows():
        if row['error_count'] == -1:
            retry_count = 0

            while retry_count < configs.inference['retry_count']:
                error_report = generate_error_all_steps(
                    row, model, tokenizer, configs, error_df, question_df
                )

                if error_report['error_count'] != -1:
                    test_df.at[index, 'error_list'] = error_report['error_list']
                    test_df.at[index, 'error_count'] = error_report['error_count']
                    test_df.at[index, 'error_class'] = error_report['error_class']
                    break
                
                retry_count += 1
                print(f"Retrying for index {index} (Attempt {retry_count})")

            if error_report['error_count'] == -1:
                print(f"Max retries reached for index {index}, setting error_count to 100")
                test_df.at[index, 'error_count'] = 100

    return test_df


def extract_generated_output(config, row, question_df):
    """Extract output based on prediction type (code/correctness/error)."""
    if config.overview['prediction'] == 'code':
        extracted = extract_code(row, question_df)
    elif config.overview['prediction'] == 'correctness':
        extracted = extract_pass_fail(row)
    elif config.overview['prediction'] == 'error':
        error_lists = row['generated_code']
        count_error_formats(error_lists)
        extracted = parse_error_list(error_lists)
    return extracted


def get_error_report(config, row, question_df, error_df):
    """Generate error report for a code snippet."""
    _, run_java_code_and_get_report, _, extract_error_from_code, _, get_question_details = get_util_functions()
    
    extracted = row['code']
    if config.overview['prediction'] == 'code':
        method_header = get_question_details(question_df, row['problem_id'])[2]
        code = extracted
        compiler_report = run_java_code_and_get_report(code)
        error_info, error_count, error_class = extract_error_from_code(compiler_report, error_df)
    
        if not error_count == 0:
            print(f"\nTotal number of errors: {error_count}, ErrorIDS: {error_class}, Error: {error_info}")
    
    elif config.overview['prediction'] == 'correctness':
        error_info = [extracted]
        error_class = [extracted]
        error_count = 1

    elif config.overview['prediction'] == 'error':
        error_info, error_count, error_class = extract_commited_errors(extracted, error_df)
        
    return pd.Series({
        "error_list": error_info,
        "error_count": error_count,
        "error_class": error_class
    })


def extract_pass_fail(row):
    """Extract pass/fail prediction from generated code."""
    input_text = str(row['generated_code']).lower().strip()
    match = re.search(r"\b(pass|fail)\b|high understanding|high confidence|to answer the questions correctly", input_text)

    if match:
        return 1 if match.group(1) == "pass" or any(
            phrase in match.group(0) for phrase in ["high understanding", "high confidence", "to answer the questions correctly"]
        ) else 0
    else:
        print("this was the input", input_text)
        return 0


def extract_commited_errors(error_list, error_df):
    """Extract committed errors from error list."""
    error_dict = dict(zip(error_df["value"], error_df["key"]))

    if isinstance(error_list, str):
        try:
            error_list = ast.literal_eval(error_list)
        except (ValueError, SyntaxError):
            print("Invalid format detected")
            return ["invalid"], -1, "-1"
    
    if not error_list: 
        print("Invalid", '*'*50)
        return ["invalid"], -1, "-1"

    if error_list == [0]:
        return ["No errors"], 0, "0"
    
    filtered_list = [error_dict.get(e, str(e)) for e in error_list if isinstance(e, int) and e != 0]
    error_class = "_".join(str(e) for e in filtered_list) if filtered_list else "0"
    
    return filtered_list, len(filtered_list), error_class 


def count_error_formats(error_lists):
    """Count different error format occurrences and log to wandb."""
    error_list = parse_error_list(str(error_lists))
    unique_errors = set(error_list)
    
    count_correct = count_errors = count_mixed = count_invalid = count_outside_range = 0
        
    if not error_list:
        count_invalid = 1
    elif unique_errors == {0}:
        count_correct = 1
    elif unique_errors.issubset(set(range(1, 10))):
        count_errors = 1
    elif 0 in unique_errors and len(unique_errors) > 1:
        count_mixed = 1
    elif not unique_errors.issubset(set(range(0, 10))):
        count_outside_range = 1

    wandb.log({
        "Correct Predictions": count_correct,
        "Errors Found": count_errors,
        "Mixed Cases": count_mixed,
        "Invalid Cases": count_invalid,
        "Outside 0-9 Predictions": count_outside_range
    })    


def parse_error_list(raw_text):
    """Parse error list from raw text."""
    try:
        if "No error" in raw_text:
            return [0]
        numbers = re.findall(r'\d+', raw_text)
        return [int(num) for num in numbers]
    except Exception:
        print("Couldn't find a digit in the generated errors", raw_text)
        return [-1]


def extract_code(row, question_df):
    """Extract code from generated output."""
    _, _, _, _, _, get_question_details = get_util_functions()
    
    method_header = get_question_details(question_df, row['problem_id'])[2]
    input_code = row['generated_code']
    
    if pd.isna(input_code) or input_code == "" or input_code is None:
        print("Code is empty")
        filler_code = "this code is empty"
        method_header_open = method_header.find('{') + 1
        input_code = f"{method_header[:method_header_open]}\n{filler_code}\n{method_header[method_header_open:]}"
    
    input_code = re.sub(r"```(.*?)```", r"\1", input_code, flags=re.DOTALL)
    input_code = re.sub(r"'''(.*?)'''", r"\1", input_code, flags=re.DOTALL)
    input_code = input_code.replace("```", "").replace("'''", "")
    input_code = re.sub(r"^[\"'`]+", "", input_code)
    input_code = re.sub(r"[\"'`]+$", "", input_code)
    
    lines = input_code.split('\n')
    code_lines = []

    for i, line in enumerate(lines):
        stripped_line = line.strip()

        if stripped_line.startswith('###'):
            if i > 1:
                break
            else:
                continue

        if stripped_line.startswith('#'):
            break

        if stripped_line.startswith('//') or stripped_line.startswith('java'):
            continue

        code_lines.append(line)

    if not code_lines:
        print("code_lines is empty")
        filler_code = "this code is empty"
        method_header_open = method_header.find('{') + 1
        code_filled = f"{method_header[:method_header_open]}\n{filler_code}\n{method_header[method_header_open:]}" 
        code = code_filled.strip()
    else:
        if lines[0].strip().startswith('public') or code_lines[0].strip().startswith('public'):
            code = '\n'.join(code_lines).strip()
        else:
            extracted_code = '\n'.join(code_lines).strip()
            method_header_open = method_header.find('{') + 1
            new_method_header = f"{method_header[:method_header_open]}\n{extracted_code}\n{method_header[method_header_open:]}"
            code = new_method_header.strip()

    return code


def generate_code_with_pipeline(examples, generator, configs):
    """Generate code using a HuggingFace pipeline (batch inference)."""
    texts = [ex['text'] for ex in examples]
    results = generator(
        texts,
        do_sample=True,
        max_new_tokens=int(configs.max_output_tokens),
        temperature=configs.temperature,
        top_k=int(configs.k),
        top_p=configs.p,
        return_full_text=False
    )
    for example, result in zip(examples, results):
        example['generated_code'] = result['generated_text']
        example['token_size'] = len(generator.tokenizer.encode(example['text'], add_special_tokens=False))
    return examples


def extract_stracoder_code(row, question_df):
    """Extract code from StarCoder model output using backtick code blocks."""
    method_header = get_question_details(question_df, row['problem_id'])[2]
    code_pattern = r"```.*?```|```(.*?)$"
    input_code = row['generated_code']
    match = re.search(code_pattern, input_code, re.DOTALL)
    if not match:
        filler_code = "this code is empty"
        method_header_open = method_header.find('{') + 1
        code = f"{method_header[:method_header_open]}\n{filler_code}\n{method_header[method_header_open:]}".strip()
    else:
        extracted_code = match.group(0).strip("`").strip()
        lines = extracted_code.split('\n')
        if lines and 'java' in lines[0]:
            lines[0] = lines[0].replace('java', '').strip()
        code = '\n'.join(lines).strip()
    return code


def extract_code_llama3(row, question_df):
    """Extract code from Llama-3 model output using ### markers and keyword stops."""
    generated_code = row['generated_code']
    if isinstance(generated_code, float) and math.isnan(generated_code):
        return None

    lines = generated_code.split('\n')
    code_lines = []
    in_code_section = False
    ignore_keywords = ['total', 'I ran', 'fill', 'Based on the', 'Question', 'question', '<',
                       '/**', '/*', 'OR', 'or', '"""', "'''", "'", '**', '-', "['"]

    for line in lines:
        stripped_line = line.strip()
        if stripped_line.startswith("### code:"):
            in_code_section = True
            code_lines.append(stripped_line[9:].strip())
        elif stripped_line.startswith("### public"):
            in_code_section = True
            code_lines.append(stripped_line[4:].strip())
        elif stripped_line.startswith("###"):
            in_code_section = True
        elif in_code_section and any(stripped_line.startswith(kw) for kw in ignore_keywords):
            break
        elif in_code_section and stripped_line.startswith("public "):
            break
        elif in_code_section and (stripped_line.startswith("#") or not stripped_line):
            break
        elif in_code_section and not stripped_line.startswith("//"):
            code_lines.append(line)
        elif not in_code_section and stripped_line and not stripped_line.startswith("#") and not stripped_line.startswith("//"):
            code_lines.append(line)

    return '\n'.join(code_lines).strip()


def extract_code_ppo(row):
    """Extract code for PPO-specific format."""
    input_code = row['generated_code']
    code_patterns = [
        r"### Response:\s*(public .+?})",
        r"### Response:\s*(public .+?)$",
        r"\s*public .+",
    ]
    
    extracted_code = None
    for pattern in code_patterns:
        match = re.search(pattern, input_code, re.DOTALL)
        if match:
            extracted_code = match.group(1).strip() if match.groups() else match.group(0).strip()
            break
    
    if not extracted_code:
        print("no match found")
        return input_code
    
    print(f"Generation:{input_code}==============================\nCode:{extracted_code}*******************************\n")
    return extracted_code


def second_extract_code(code):
    """Second pass code extraction for cleaning."""
    changed = False
    print("second extraction called", code)
    lines = code.split('\n')
    code_lines = []
    in_code_section = False

    for line in lines:
        stripped_line = line.strip()

        if stripped_line.startswith("public"):
            in_code_section = True

        if in_code_section:
            if any(stripped_line.startswith(kw) for kw in ["[INST]", "Question", "Note:", "SYS OUTPUT", "[/INST]"]):
                changed = True
                print(f"doing the second code extraction \n{'-'*60}\n")
                break
            code_lines.append(line)

    extracted_code = '\n'.join(code_lines).strip()
    print("extracted_code after second extraction", extracted_code)
    return changed, extracted_code
