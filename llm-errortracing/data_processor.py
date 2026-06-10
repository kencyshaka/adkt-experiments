import os
import sys

import torch
import wandb
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datasets import Dataset

# --- Make sibling modules / packages importable (package dir has a hyphen) ---
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (_THIS_DIR,
           os.path.abspath(os.path.join(_THIS_DIR, '..')),
           os.path.abspath(os.path.join(_THIS_DIR, '..', '..'))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from common.util import get_model_name, handle_t5_input_limit, get_errorID_embeddings
except ImportError:
    from util import get_model_name, handle_t5_input_limit, get_errorID_embeddings
from evaluation import get_error_reward, get_codebleu_reward
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

def format_prompt(example, error_dict, tokenizer, config):
    EOS_TOKEN = tokenizer.eos_token
     
    system_prompt = """
        You are an advanced knowledge tracing expert and coding assistant. 
        Your role is to track the learner’s problem-solving history and knowledge components to assess their learning progress. 
        Avoid verbosity and explanations in your responses.
    """
    if "CodeLlama" in config.model['name'] or "Mistral" in config.model['name']:
       
        prompt  = f"""### Instruction: <s>[INST] <<SYS>>\n {system_prompt}\n<</SYS>>\n\n

                      ### Input:
                           <s>[INST] {example["input_text"].strip()}
                           [/INST]
            
                      ### Response:
                        """
        if config.model['train'] and config.overview['prediction'] == 'code' and not config.model['with_PPO'] :
            prompt += f'{example["target_code"]}'
        elif config.model['train'] and config.overview['prediction'] == 'correctness':
            prompt += f'{example["target_correctness"]}'
        elif config.model['train'] and config.overview['prediction'] == 'error':
            processed_errors = process_target_errors(example["target_errors"], error_dict)
           # print("In the error", processed_errors, "before ", example["target_errors"])
            prompt += f'{processed_errors}'            
        #prompt += '</s>'

    if "Llama-3.1" in config.model['name']:

        prompt  = f"""### Instruction: <|begin_of_text|><|start_header_id|>system<|end_header_id|>
                        {system_prompt}<|eot_id|>
        
                        ### Input:
                           <|start_header_id|>user<|end_header_id|>
                        {example["input_text"].strip()}
                       Output only the code enclosed in triple single quotes (''').
                       <|eot_id|>

                        ### Response:<|start_header_id|>assistant<|end_header_id|>
                        """
        if config.model['train'] and not config.model['with_PPO']:                 
            prompt += f'{example["target_code"]}'                
    
    if "starcoder2" in config.model['name'] or "codet5" in config.model['name']:    
        
        prompt  =   f"""### Instruction: {system_prompt}
    
                    ### Input:
                            {example["input_text"].strip()}

                    ### Response:
                    """
        if config.model['train'] and config.overview['prediction'] == 'code' and not config.model['with_PPO'] :
            prompt += f'{example["target_code"]}'
        elif config.model['train'] and config.overview['prediction'] == 'correctness':
            prompt += f'{example["target_correctness"]}'
        elif config.model['train'] and config.overview['prediction'] == 'error':
            processed_errors = process_target_errors(example["target_errors"], error_dict)
           # print("In the error", processed_errors, "before ", example["target_errors"])
            prompt += f'{processed_errors}'
    
    if "codet5" in config.model['name']:
        label = ""
        prompt  =   f"""### Instruction: {system_prompt}
    
                    ### Input:
                            {example["input_text"].strip()}

                    ### Response:
                    """
        if config.model['train']: 
            if config.overview['prediction'] == 'code' and not config.model['with_PPO'] :
                label = f'{example["target_code"]}'
            elif config.model['train'] and config.overview['prediction'] == 'correctness':
                label = f'{example["target_correctness"]}'
            elif config.model['train'] and config.overview['prediction'] == 'error':
                processed_errors = process_target_errors(example["target_errors"], error_dict)
            # print("In the error", processed_errors, "before ", example["target_errors"])
                label = f'{processed_errors}'
            
            prompt_truncated = handle_t5_input_limit(prompt,tokenizer, config) 
            padding = "max_length"
            
            input_ids = tokenizer(prompt_truncated, max_length=(config.max_seq_length-config.max_output_tokens),  
                                    padding=padding, truncation=True, return_tensors="pt") #.input_ids,
            labels = tokenizer(label,  max_length=config.max_output_tokens, padding=padding, truncation=True, return_tensors="pt") #.input_ids
                    

            # If we are padding here, replace all tokenizer.pad_token_id in the labels by -100 when we want to ignore
            # padding in the loss.
            if padding == "max_length":
                labels["input_ids"] = [[(la if la != tokenizer.pad_token_id else -100) for la in label]for label in labels['input_ids']]
                
                #for label in labels['input_ids']:
                    #for la in label:
                      #  print(tokenizer.pad_token_id)
                       # print("la",la, la != tokenizer.pad_token_id)
                        #labels["input_ids"] = 
            #print("input_ids:", input_ids["input_ids"].shape)
            #print("attention_mask:", input_ids["attention_mask"].shape)
            #print("labels:", labels["input_ids"].shape)
            
            # Return inputs and labels as tensors
            return {
                "input_ids": input_ids["input_ids"][0],  # Get the tensor
                "attention_mask": input_ids["attention_mask"][0],  # Get the tensor
                "labels": labels["input_ids"][0]  # Get the processed labels as tensor
            }
            '''
            return {
                    "input_ids": input_ids,
                    "labels": labels #["input_ids"]
                    }
            '''
    if config.model['unsloth']:
        prompt = prompt + EOS_TOKEN
       
    return {"text": prompt}


def process_target_errors(error_str, error_dict):
    """
    Converts an error string like "0", "2", or "1_2_3" into a list of corresponding error names.
    """
    # Convert "0" directly to [0]
    if error_str.strip() == "0":
        error_ids = [0]
    else:
        # Split by "_" and convert to a list of integers
        error_ids = list(map(int, error_str.split("_")))

    # Map error IDs to their descriptions
    error_values = [error_dict.get(err_id) for err_id in error_ids]

    return error_values


def generate_multilabel_inputs(example, error_dict, tokenizer, config):
    tokenizer.pad_token = tokenizer.eos_token
    system_prompt = """
        You are an advanced knowledge tracing expert and coding assistant. 
        Your role is to track the learner’s problem-solving history and knowledge components to assess their learning progress. 
        Avoid verbosity and explanations in your responses.
    """
    if "CodeLlama" in config.model['name'] or "Mistral" in config.model['name']:

        text  = f"""### Instruction: <s>[INST] <<SYS>>\n {system_prompt}\n<</SYS>>\n\n

                      ### Input:
                           <s>[INST] {example["input_text"].strip()}
                           [/INST]
            
                      ### Response:
                        """
    elif "codet5" in config.model['name']:
        
        text  =   f"""### Instruction: {system_prompt}
    
                    ### Input:
                            {example["input_text"].strip()}

                    ### Response:
                    """
    tokenized_input = tokenizer(text, return_tensors="pt")

    if config.model['train'] and config.overview['prediction'] == 'correctness':
        label = f'{example["target_correctness"]}'
    elif config.model['train'] and config.overview['prediction'] == 'error':
        labels =  [get_errorID_embeddings(error_dict, example["target_errors"], config)]
        labels = np.array(labels, dtype=int)
        #print(f'label: {labels}  error: {example["target_errors"]}')
    
    tokenized_input['labels'] = torch.tensor(labels, dtype=torch.long)
    
    return tokenized_input 


def tokenize_function(category,row,error_dict,tokenizer,config):
     
    if category != "test":
        config.model['train'] = False
    else:
        config.model['train'] = True

    prompt = format_prompt(row, error_dict, tokenizer, config)
    
    input_tokens = tokenizer(prompt['text'], return_tensors="pt").to(DEVICE)

    return {"token_size": len(input_tokens['input_ids'][0].tolist())}


def generate_ppo_inputs(example, tokenizer, config):
    prompt = format_prompt(example, tokenizer, config)
    #print("prompt-----------------",prompt)
    input_tokens = tokenizer(prompt['text'])
    
    return { "input_ids": input_tokens['input_ids'], # prompt
             "attention_mask": input_tokens['attention_mask'], 
             "query": tokenizer.decode(input_tokens["input_ids"])   
            }

def generate_preference_inputs(example,error_df,tokenizer,config):
    prompt = format_prompt(example,error_df,tokenizer,config)

    # error difference estimation
    #error_score = get_error_reward(example,example['target_errors'],error_df,config)

    # evaluation of code similarity
    #codebleu_score, _ = get_codebleu_reward(example,example['target_code'])

    # combine the evaluation
    #score = error_score  + codebleu_score #maximum can be 2
    
    return { "prompt": prompt['text']
            }

def process_dataset(data: Dataset, tokenizer, error_df, config):
    error_dict = dict(zip(error_df["key"], error_df["value"]))
    print(error_dict)
    if not config.model['train']:
        return (data.map(lambda example: format_prompt(example, error_dict, tokenizer, config), batched=False)) 
    elif config.model['with_PPO']:
        return (
                data.shuffle(seed=config.seed)
                    .map(lambda example: generate_ppo_inputs(example, tokenizer, config), batched=False)
                    .remove_columns(
                         [
                        "user_id",
                        "input_text",
                        "raw_target_errors",
                        ]  
                    )
                    #.rename_column("target_code", "response")
             )
    elif config.model['with_ORPO'] or config.model['with_DPO']:
        # return (data.shuffle(seed=config.seed)
        #             .map(lambda example: generate_preference_inputs(example,error_df,tokenizer,config), batched=False)
        #             .remove_columns(
        #              [
        #                 "user_id",
        #                 "problem_id",
        #                 "grade",
        #                 "input_text",
        #                 "target_errors",
        #                 "raw_target_errors",
        #                 "target_correctness",
        #                 # 'generated_code', 'input_ids','token_size', 'output_ids', 'error_list', 'error_count', 'error_class', 'error_score', 'syntax', 'dfg', 'ngram', 'weighted_gram', 'reward', 
        #              ]
        #             )
        #             .rename_column("target_code", "chosen")
        #             .rename_column("code", "rejected")
        #             # Filter out rows where `similarity` is greater than 1.5
        #             #.filter(lambda example: example["similarity"] <= config.similarity) 

        ds = (
            data.shuffle(seed=config.seed)
            .map(lambda example: generate_preference_inputs(example, error_df, tokenizer, config), batched=False)
        )
        print("Columns before removal:", ds.column_names)

        cols_to_remove = [
            "user_id",
            "problem_id",
            "grade",
            "input_text",
            "target_errors",
            "raw_target_errors",
            "target_correctness",
            "generated_code",
            "input_ids",
            "token_size",
            "output_ids",
            "error_list",
            "error_count",
            "error_class",
            "error_score",
            "syntax",
            "dfg",
            "ngram",
            "weighted_gram",
            "reward",
        ]

        # Keep only columns that actually exist before attempting to remove them
        cols_present = [c for c in cols_to_remove if c in ds.column_names]
        if cols_present:
            ds = ds.remove_columns(cols_present)

        # Rename only if the columns exist
        if "target_code" in ds.column_names:
            ds = ds.rename_column("target_code", "chosen")
        if "code" in ds.column_names:
            ds = ds.rename_column("code", "rejected")
                
        return ds
    elif config.model['with_Multi']:
        return (data.shuffle(seed=config.seed)
                    .map(lambda example: generate_multilabel_inputs(example, error_dict, tokenizer, config), batched=False)
                    .remove_columns(
                     [
                        "user_id",
                        "problem_id",
                        "grade",
                        "input_text",
                        "raw_target_errors",
                        'target_correctness',
                        'target_errors',
                        'target_code'
                     ]
                    )
                )
    else:   
        return (
                data.shuffle(seed=config.seed)
                    .map(lambda example: format_prompt(example, error_dict, tokenizer, config), batched=False)
                    .remove_columns(
                     [
                        "user_id",
                        "problem_id",
                        "grade",
                        "input_text",
                        "raw_target_errors",
                        'target_correctness', 
                        'target_errors', 
                        'target_code'
                     ]
                    ) 
             )


def perform_dataset_disitribution(train,train_combined,error_df,tokenizer, output_path,config):

#        train = Dataset.from_pandas(train)
 #       train_combined = Dataset.from_pandas(train_combined)
        error_dict = dict(zip(error_df["key"], error_df["value"]))

        tokenized_train = train.map(lambda row: tokenize_function("train",row, error_dict, tokenizer,config)) #axis =1
        tokenized_train_combined = train_combined.map(lambda row: tokenize_function("train",row, error_dict, tokenizer,config))

        train_dataset = tokenized_train.to_pandas()
        train_combined_dataset = tokenized_train_combined.to_pandas() #

        print("tokenized_datasets for train_combined_dataset and train_dataset", train_combined_dataset.shape, train_dataset.shape)

        wandb.log({
                "max_train": max(train_dataset['token_size']),
                "min_train": min(train_dataset['token_size']),
                "max_train_combined": max(train_combined_dataset['token_size']),
                "min_train_combined": min(train_combined_dataset['token_size']),
               # "max_test": max(test_dataset['token_size']),
               # "min_test": min(test_dataset['token_size']),
            })
        model_name=get_model_name(config)
        plot_token_distribution(config,model_name,"fall",train_dataset['token_size'],max_val=max(train_combined_dataset['token_size']))
        plot_token_distribution(config,model_name,"fall_spring",train_combined_dataset['token_size'],max_val=max(train_combined_dataset['token_size']))


def plot_token_distribution(config, model_name, name, token_sizes,specific_mark=2000, min_val=200, max_val=4000, interval=200):
    # Determine minimum and maximum token sizes
    min_token_size = min(token_sizes)
    max_token_size = max(token_sizes)

    print(f"The interval is:{interval} \n the max:{max_token_size}. We set max: {max_val}\n the min: {min_token_size}. we set min{min_val}")

    # Create bins with a step size of 100
    bins = np.arange(min_val, max_val + interval, interval)

    # Create histogram with the custom bins
    plt.figure(figsize=(12, 8))
    plt.hist(token_sizes, bins=bins, edgecolor='black')

    # Draw a red vertical line at 2200
    plt.axvline(x=specific_mark, color='red', linestyle='--', linewidth=2, label=f'max_context {specific_mark}')
    # Labeling and title
    plt.xlabel('Token Size', fontsize=11)
    plt.ylabel('Frequency', fontsize=14)
    plt.title(model_name)

    # Set custom tick marks including the specific point
    plt.xticks(bins, [f'{int(tick):,}' for tick in bins], rotation=60)

    # Save plot to a PDF file
    assignments = [439,487,492,494,502]
    num_assignments = config['overview']['num_assignments']
    summary = config['overview']['summary']
    filter_assignment = assignments[num_assignments-1]
    filename = f"{filter_assignment}_{summary}_{num_assignments}.pdf"
    print("saving file at--------------",filename)

    plt.savefig(filename, format='pdf')
    wandb.save(filename)

    filename = filename.replace('.pdf', '.eps')
    plt.savefig(filename, format='eps')
    wandb.save(filename)

    # Close the plot to free up memory
    plt.close()
