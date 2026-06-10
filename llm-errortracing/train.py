"""
Training logic for LLM Error Tracing experiments.

Provides SFT / PPO / ORPO / DPO / Seq2Seq / multilabel trainers. Heavy
dependencies (torch, transformers, trl, unsloth, peft) are required to actually
run training, but the pure helpers (compute_metrics, collator,
print_number_of_trainable_model_parameters) can be imported and tested without
a GPU.
"""
import os
import sys
import functools

# --- Make sibling modules importable (package dir has a hyphen) -------------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, '..', '..'))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
_ADKT = os.path.abspath(os.path.join(_THIS_DIR, '..'))
if _ADKT not in sys.path:
    sys.path.insert(0, _ADKT)

import torch
import pandas as pd
import numpy as np
import torch.nn.functional as F
from sklearn.metrics import f1_score
from peft import (
    LoraConfig, PeftModel, get_peft_model, TaskType,
    prepare_model_for_kbit_training,
)
from transformers.utils import is_torch_bf16_available
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    Trainer,
)
# trl: Transformer Reinforcement Learning library
from trl import (
    PPOTrainer,
    PPOConfig,
    AutoModelForCausalLMWithValueHead,
    create_reference_model,
    SFTTrainer,
    ORPOConfig,
    ORPOTrainer,
    DPOTrainer,
)
from unsloth import FastLanguageModel, is_bfloat16_supported, PatchDPOTrainer
from trl.core import LengthSampler
from accelerate import dispatch_model
from datasets import Dataset, concatenate_datasets
from data_loader import check_model_path
from model import generate_all_steps
from tqdm import tqdm
tqdm.pandas()
import wandb


def _get_evaluation_functions():
    """Lazy import of evaluation helpers (evaluation.py may be migrated later)."""
    from evaluation import (
        pattern_match_reward_system, evaluate_multilabel_classification,
        compute_code_bleu, get_errorID_embeddings,
    )
    return (pattern_match_reward_system, evaluate_multilabel_classification,
            compute_code_bleu, get_errorID_embeddings)


def get_peft_config(configs):
    lora_r = 16
    lora_alpha = 32
    lora_dropout = 0.1

    if "codet5" in configs.model['name']:
        lora_target_modules = ["qkv_proj", "out_proj", "fc_in", "q_attn", "fc_out"]
        task_type = TaskType.SEQ_2_SEQ_LM  # FLAN-T5
    elif configs.model['with_Multi']:
        lora_target_modules = [
            "q_proj", "up_proj", "o_proj", "k_proj",
            "down_proj", "gate_proj", "v_proj",
        ]
        task_type = TaskType.SEQ_CLS
    else:
        lora_target_modules = [
            "q_proj", "up_proj", "o_proj", "k_proj",
            "down_proj", "gate_proj", "v_proj",
        ]
        task_type = "CAUSAL_LM"

    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=lora_target_modules,
        bias="none",
        task_type=task_type,
    )
    return peft_config


def get_peft_unsloth(model):
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_alpha=32,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
        use_rslora=False,
        loftq_config=None,
    )
    return model


def seq2seq_trainer(configs, train_dataset, val_dataset, model, tokenizer, result_file):
    print("performing Seq2Seq fine-tuning ----------------------------")
    model_peft = get_peft_model(model, get_peft_config(configs))

    print(f'PEFT model parameters to be updated:\n{print_number_of_trainable_model_parameters(model_peft)}\n')

    training_arguments = Seq2SeqTrainingArguments(
        per_device_train_batch_size=configs.batch_size,
        gradient_accumulation_steps=int(configs.gradient_accumulation),
        optim="paged_adamw_32bit",
        logging_steps=2,
        learning_rate=float(configs.lr),
        fp16=True,
        bf16=False,
        max_grad_norm=0.3,
        num_train_epochs=configs.epochs,
        eval_strategy="steps",
        eval_steps=0.1,
        per_device_eval_batch_size=configs.batch_size,
        eval_accumulation_steps=int(configs.gradient_accumulation),
        warmup_ratio=0.05,
        save_strategy="epoch",
        group_by_length=True,
        output_dir=result_file,
        report_to="wandb",
        save_safetensors=True,
        weight_decay=0.001,
        lr_scheduler_type="cosine",
        seed=configs.seed,
    )

    # Set decoder_start_token_id
    if model_peft.config.decoder_start_token_id is None:
        if tokenizer.bos_token_id is not None:
            model_peft.config.decoder_start_token_id = tokenizer.bos_token_id
        else:
            model_peft.config.decoder_start_token_id = tokenizer.pad_token_id

    # Set pad_token_id
    if model_peft.config.pad_token_id is None:
        if tokenizer.pad_token_id is not None:
            model_peft.config.pad_token_id = tokenizer.pad_token_id
        else:
            model_peft.config.pad_token_id = tokenizer.eos_token_id

    print("Updated decoder_start_token_id:", model_peft.config.decoder_start_token_id)
    print("Updated pad_token_id:", model_peft.config.pad_token_id)

    label_pad_token_id = -100
    data_collator = DataCollatorForSeq2Seq(
        tokenizer,
        model=model_peft,
        padding=True,
        label_pad_token_id=label_pad_token_id,
        pad_to_multiple_of=8,
    )

    trainer = Seq2SeqTrainer(
        model=model_peft,
        args=training_arguments,
        data_collator=data_collator,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
    )

    trainer.train()
    print("the model", trainer.model)
    print(f"I have saved the unsloth trained model at {result_file}")


class CustomDataCollatorForSeq2Seq(DataCollatorForSeq2Seq):
    def __call__(self, features):
        batch = super().__call__(features)
        if "labels" in batch and batch["labels"] is not None:
            batch["labels"] = batch["labels"].to(batch["input_ids"].device)
        return batch


def multilabel_trainer(configs, train_dataset, val_dataset, model, tokenizer, result_file):
    print("performing multilabel fine-tuning ----------------------------")
    print(model)
    if configs.model['unsloth']:
        model_peft = get_peft_unsloth(model)
    else:
        model = prepare_model_for_kbit_training(model)
        model_peft = get_peft_model(model, get_peft_config(configs))

    model_peft.config.pad_token_id = tokenizer.pad_token_id
    print(f'PEFT model parameters to be updated:\n{print_number_of_trainable_model_parameters(model_peft)}\n')

    # Calculate label weights for entire dataset
    combined_dataset = concatenate_datasets([train_dataset, val_dataset])
    all_labels = np.array(combined_dataset['labels'])
    class_counts = all_labels.sum(axis=0)
    total_samples = len(all_labels)
    label_weights = total_samples / (len(class_counts) * class_counts)
    print(f'label_weights {label_weights} class_counts {class_counts}')

    training_args = TrainingArguments(
        output_dir=result_file,
        report_to="wandb",
        learning_rate=float(configs.lr),
        per_device_train_batch_size=configs.batch_size,
        gradient_accumulation_steps=int(configs.gradient_accumulation),
        num_train_epochs=configs.epochs,
        weight_decay=0.01,
        eval_strategy="steps",
        eval_steps=0.1,
        per_device_eval_batch_size=8,
        eval_accumulation_steps=4,
        save_strategy='epoch',
        logging_steps=4,
    )

    trainer = CustomTrainer(
        model=model_peft,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=functools.partial(collate_fn, tokenizer=tokenizer),
        compute_metrics=compute_metrics,
        label_weights=torch.tensor(label_weights, device=model.device),
    )
    torch.cuda.empty_cache()
    trainer.train()
    trainer.save_model()
    print("the model", trainer.model)


# define custom batch preprocessor
def collate_fn(batch, tokenizer):
    dict_keys = ['input_ids', 'attention_mask', 'labels']
    d = {k: [dic[k] for dic in batch] for k in dict_keys}

    d['input_ids'] = [inp.view(-1) for inp in d['input_ids']]
    d['attention_mask'] = [mask.view(-1) for mask in d['attention_mask']]

    d['input_ids'] = torch.nn.utils.rnn.pad_sequence(
        d['input_ids'], batch_first=True, padding_value=tokenizer.pad_token_id
    )
    d['attention_mask'] = torch.nn.utils.rnn.pad_sequence(
        d['attention_mask'], batch_first=True, padding_value=0
    )
    d['labels'] = torch.stack(d['labels']).squeeze(1)
    return d


# define which metrics to compute for evaluation
def compute_metrics(p):
    predictions, labels = p
    f1_micro = f1_score(labels, predictions > 0, average='micro')
    f1_macro = f1_score(labels, predictions > 0, average='macro')
    f1_weighted = f1_score(labels, predictions > 0, average='weighted')
    return {
        'f1_micro': f1_micro,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted,
    }


class CustomTrainer(Trainer):
    def __init__(self, label_weights, **kwargs):
        super().__init__(**kwargs)
        self.label_weights = label_weights

    def compute_loss(self, model, inputs, return_outputs=False):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        loss = F.binary_cross_entropy_with_logits(logits, labels.to(torch.float32))
        return (loss, outputs) if return_outputs else loss


def sft_trainer(configs, train_dataset, val_dataset, model, tokenizer, result_file):
    print("performing SFT fine-tuning ----------------------------")

    if configs.model['unsloth']:
        peft_model_instance = get_peft_unsloth(model)
        print("i am in unsloth peft")
    else:
        peft_model_instance = get_peft_model(model, get_peft_config(configs))

    print(f'PEFT model parameters to be updated:\n{print_number_of_trainable_model_parameters(peft_model_instance)}\n')

    training_arguments = TrainingArguments(
        per_device_train_batch_size=configs.batch_size,
        gradient_accumulation_steps=int(configs.gradient_accumulation),
        optim="paged_adamw_32bit",
        logging_steps=2,
        learning_rate=float(configs.lr),
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        max_grad_norm=0.3,
        num_train_epochs=configs.epochs,
        eval_strategy="steps",
        eval_steps=0.1,
        per_device_eval_batch_size=1,
        eval_accumulation_steps=8,
        warmup_ratio=0.05,
        save_strategy="epoch",
        group_by_length=True,
        output_dir=result_file,
        report_to="wandb",
        save_safetensors=True,
        weight_decay=0.001,
        lr_scheduler_type="cosine",
        seed=configs.seed,
    )

    if configs.model['with_val']:
        df = val_dataset.to_pandas()
        df['grade'] = pd.to_numeric(df['grade'], errors='coerce').fillna(0.0)
        val_dataset = Dataset.from_pandas(df)
        combined_dataset = concatenate_datasets([train_dataset, val_dataset])
        print("the new dataset is ", combined_dataset)
        trainer = SFTTrainer(
            model=peft_model_instance,
            train_dataset=combined_dataset,
            dataset_text_field="text",
            max_seq_length=int(configs.max_seq_length),
            tokenizer=tokenizer,
            args=training_arguments,
        )
    else:
        trainer = SFTTrainer(
            model=peft_model_instance,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            dataset_text_field="text",
            max_seq_length=int(configs.max_seq_length),
            tokenizer=tokenizer,
            args=training_arguments,
        )

    if configs.model['fsdp']:
        if getattr(trainer.accelerator.state, "fsdp_plugin", None):
            from peft.utils.other import fsdp_auto_wrap_policy
            fsdp_plugin = trainer.accelerator.state.fsdp_plugin
            fsdp_plugin.auto_wrap_policy = fsdp_auto_wrap_policy(trainer.model, trainer.lora_config)

    trainer.train()
    if trainer.is_fsdp_enabled:
        trainer.accelerator.state.fsdp_plugin.set_state_dict_type("FULL_STATE_DICT")

    trainer.save_model()
    print("the model", trainer.model)
    print(f"I have saved the unsloth trained model at {result_file}")


def get_peft_instance_from_checkpoint(model, saved_model_path, configs):
    if configs.model['continue_from_checkpoint'] and configs.model['fine-tuned_model']:
        model_path, _ = check_model_path(saved_model_path, "train", configs)
        print("performing PPO fine-tuning from checkpoint from +SFT, PPO model saved at ", model_path, '-'.join('' for x in range(120)))
        model_instance = PeftModel.from_pretrained(
            model, model_path, lora_config=get_peft_config(configs), is_trainable=True,
        )
    elif configs.model['continue_from_checkpoint'] and not configs.model['fine-tuned_model']:
        model_path, _ = check_model_path(saved_model_path, "train", configs)
        print("performing PPO fine-tuning from checkpoint no +SFT model, PPO model saved at ", model_path, '-'.join('' for x in range(120)))
        model_instance = PeftModel.from_pretrained(
            model, model_path, lora_config=get_peft_config(configs), is_trainable=True,
        )
    elif not configs.model['continue_from_checkpoint'] and configs.model['fine-tuned_model']:
        configs.model['with_PPO'] = False
        model_path, _ = check_model_path(saved_model_path, "train", configs)
        configs.model['with_PPO'] = True
        print("performing PPO fine-tuning from scratch with SFT-finetuned model saved at ", model_path, '-'.join('' for x in range(120)))
        model_instance = PeftModel.from_pretrained(
            model, model_path, lora_config=get_peft_config(configs), is_trainable=True,
        )
    else:
        model_instance = get_peft_model(model, get_peft_config(configs))
        print("performing PPO fine-tuning from scratch without SFT model.", '-'.join('' for x in range(120)))

    return model_instance


def ppo_trainer(configs, train_dataset, val_dataset, model_name, model, saved_model_path, tokenizer, error_df, question_df, result_file):
    print("performing PPO fine-tuning", '-'.join('' for x in range(150)))

    (pattern_match_reward_system, _evaluate_multilabel_classification,
     _compute_code_bleu, _get_errorID_embeddings) = _get_evaluation_functions()

    data = train_dataset
    print("the new dataset is ", data)

    peft_model_instance = get_peft_instance_from_checkpoint(model, saved_model_path, configs)
    print(f'PEFT model parameters to be updated:\n{print_number_of_trainable_model_parameters(peft_model_instance)}\n')

    ppo_model = AutoModelForCausalLMWithValueHead.from_pretrained(peft_model_instance, torch_dtype=torch.bfloat16, is_trainable=True)
    print(f'PPO model parameters to be updated (ValueHead + 4096 params):\n{print_number_of_trainable_model_parameters(ppo_model)}\n')
    print(ppo_model.v_head)

    ref_model = create_reference_model(ppo_model)
    print(f'Reference model parameters to be updated:\n{print_number_of_trainable_model_parameters(ref_model)}\n')

    config = PPOConfig(
        model_name=model_name,
        learning_rate=float(configs.lr),
        ppo_epochs=configs.epochs,
        mini_batch_size=configs.mini_batch_size,
        batch_size=configs.batch_size,
        log_with="wandb",
        optimize_device_cache=True,
        gradient_accumulation_steps=int(configs.gradient_accumulation),
        remove_unused_columns=False,
    )

    ppo_trainer = PPOTrainer(
        config=config,
        model=ppo_model,
        ref_model=ref_model,
        tokenizer=tokenizer,
        dataset=data,
        data_collator=collator,
    )

    max_ppo_steps = configs.max_ppo_steps
    max_new_tokens = int(configs.max_output_tokens)

    generation_kwargs = {
        "min_length": 10,
        "max_new_tokens": max_new_tokens,
        "top_k": 0,
        "top_p": 1.0,
        "temperature": configs.temperature,
        "do_sample": True,
    }
    for step, batch in tqdm(enumerate(ppo_trainer.dataloader)):
        print(f"at the step {step}")
        if step >= max_ppo_steps:
            break

        generated_response = []
        output_tensors = []
        rewards = []
        example = {}
        table = wandb.Table(columns=[
            "Ground Truth Code", "Generated Code", "Target Errors",
            "Error Class", "F1 Score Macro", "CodeBLEU Score", "Reward",
        ])
        input_ids = batch["input_ids"]
        attention_masks = batch["attention_mask"]
        prompt_tensors = [torch.tensor(t).to("cuda") for t in input_ids]
        for i in range(len(batch['query'])):
            example['text'] = batch['query'][i]
            example['problem_id'] = batch['problem_id'][i]

            code_tensor = ppo_trainer.generate(prompt_tensors[i], **generation_kwargs)
            output_tensor = code_tensor.squeeze()[-max_new_tokens:]
            code = tokenizer.decode(output_tensor.squeeze(), skip_special_tokens=True)

            output_tensors.append(output_tensor)
            generated_response.append(code)

            example['problem_id'] = batch['problem_id'][i]
            example['generated_code'] = code
            generated_error_report = generate_all_steps(example, model, model_name, tokenizer, configs, error_df, question_df)
            reward_list = pattern_match_reward_system(batch['target_errors'][i], batch['target_code'][i], generated_error_report, error_df, configs)
            ground_truth_code, generated_code, target_errors, error_class, f1_score_macro, codebleu_score, reward_value = reward_list

            codebleu_score_rounded = [round(value, 2) for value in codebleu_score]
            table.add_data(
                ground_truth_code, generated_code, target_errors, error_class,
                f1_score_macro, codebleu_score_rounded, reward_value,
            )
            rewards.append(reward_value)

        batch["response"] = generated_response
        reward_tensors = [torch.tensor(reward) for reward in rewards]

        if (step % configs.ppo_saving_steps) == 0:
            print(f"saving the model {'*'.join('' for x in range(200))}")
            intermediate_file = f"{result_file}/{step}/"
            ppo_trainer.save_pretrained(intermediate_file)
            wandb_filename = f"results_table_{step}"
            wandb.log({wandb_filename: table})

        stats = ppo_trainer.step(prompt_tensors, output_tensors, reward_tensors)
        ppo_trainer.log_stats(stats, batch, reward_tensors)

        print(f'objective/kl: {stats["objective/kl"]}')
        print(f'ppo/returns/mean: {stats["ppo/returns/mean"]}')
        print(f'ppo/policy/advantages_mean: {stats["ppo/policy/advantages_mean"]}')
        print('-'.join('' for x in range(100)))

    ppo_trainer.save_pretrained(result_file)
    print("the model", ppo_trainer.model)


def dpo_trainer(configs, train_dataset, val_dataset, model, sft_model_path, tokenizer, result_file):
    # NOTE: full DPO implementation is preserved (commented) in the original
    # LLMs-ErrorTracing/src/train.py pending DPOConfig API stabilisation.
    print(f"chosen: {train_dataset[10]['chosen']}\nrejected: {train_dataset[10]['rejected']}")


def orpo_trainer(configs, train_dataset, val_dataset, model, tokenizer, result_file):
    print("performing ORPO fine-tuning", '-'.join('' for x in range(150)))

    if configs.model['unsloth']:
        PatchDPOTrainer()
        model = get_peft_unsloth(model)

    orpo_args = ORPOConfig(
        learning_rate=float(configs.lr),
        beta=0.1,
        lr_scheduler_type="linear",
        max_length=3300,
        max_prompt_length=3200,
        max_completion_length=configs.max_output_tokens,
        per_device_train_batch_size=configs.batch_size,
        per_device_eval_batch_size=configs.batch_size,
        eval_accumulation_steps=int(configs.gradient_accumulation),
        gradient_accumulation_steps=int(configs.gradient_accumulation),
        optim="paged_adamw_32bit",
        num_train_epochs=configs.epochs,
        eval_strategy="steps",
        eval_steps=0.2,
        logging_steps=1,
        save_strategy="epoch",
        save_safetensors=True,
        warmup_ratio=0.05,
        report_to="wandb",
        seed=configs.seed,
        output_dir=result_file,
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
    )

    trainer = ORPOTrainer(
        model=model,
        args=orpo_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
    )

    if configs.model['fsdp']:
        if getattr(trainer.accelerator.state, "fsdp_plugin", None):
            from peft.utils.other import fsdp_auto_wrap_policy
            fsdp_plugin = trainer.accelerator.state.fsdp_plugin
            fsdp_plugin.auto_wrap_policy = fsdp_auto_wrap_policy(trainer.model, trainer.lora_config)

    trainer.train()
    trainer.save_model()
    print("the model", trainer.model)

    if configs.model['unsloth']:
        model.save_pretrained(f"{result_file}_2")
        tokenizer.save_pretrained(f"{result_file}_2")
        print(f"I have saved the unsloth trained model at {result_file}_2")


def print_number_of_trainable_model_parameters(model):
    trainable_model_params = 0
    all_model_params = 0
    for _, param in model.named_parameters():
        all_model_params += param.numel()
        if param.requires_grad:
            trainable_model_params += param.numel()
    return (f"trainable model parameters: {trainable_model_params}\n"
            f"all model parameters: {all_model_params}\n"
            f"percentage of trainable model parameters: "
            f"{100 * trainable_model_params / all_model_params:.2f}%")


def collator(data):
    print("Batch keys:", data[0].keys())
    return dict((key, [d[key] for d in data]) for key in data[0])
