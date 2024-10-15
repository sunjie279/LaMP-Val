import os
# os.environ['CUDA_VISIBLE_DEVICES'] = '0'
from typing import List
import torch
import transformers
from transformers import EarlyStoppingCallback
import warnings
warnings.filterwarnings("ignore")
import json

from peft import (
    LoraConfig,
    get_peft_model,
)
from transformers import AutoModelForCausalLM, AutoTokenizer
from utils import get_prompt, tokenize, set_seed, preprocess_logits_for_metrics

def train(
    base_model: str = "",
    data_dir: str = "",
    output_dir: str = "",
    seed: int = 0,
    # lora hyperparams
    lora_r: int = 16,
    lora_alpha: int = 8,
    lora_dropout: float = 0.05,
    lora_target_modules: List[str] = ["q_proj", "v_proj", "k_proj", "o_proj"],
    # training hyperparams
    batch_size: int = 64,
    micro_batch_size: int = 16,
    num_epochs: int = 3,
    learning_rate: float = 1e-4,
    cutoff_len: int = 256,
    eval_step: int = 5,
    # ablation study
    reason: bool = True,
    guide_sign: bool = True,
):
    set_seed(seed)
    gradient_accumulation_steps = batch_size // micro_batch_size
    print(f"gradient_accumulation_steps: {gradient_accumulation_steps}")

    device_map = "auto"
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    ddp = world_size != 1
    if ddp:
        device_map = {"": int(os.environ.get("LOCAL_RANK") or 0)}
        gradient_accumulation_steps = gradient_accumulation_steps // world_size

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float16,
        device_map=device_map,
    )
    config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=lora_target_modules,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, config)
    if not ddp and torch.cuda.device_count() > 1:
        model.is_parallelizable = True
        model.model_parallel = True
        
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer.add_special_tokens({"pad_token": "<pad>"})
    tokenizer.pad_token = "<pad>"
    model.resize_token_embeddings(len(tokenizer))
    tokenizer.padding_side = "left"  # Allow batched inference

    with open(os.path.join(data_dir, 'train.json'), 'r') as f:
        train_json = json.load(f)
    with open(os.path.join(data_dir, 'valid.json'), 'r') as f:
        valid_json = json.load(f)
    train_prompt = [get_prompt(data_point, reason=reason, guide_sign=guide_sign, test=False) for data_point in train_json]
    valid_prompt = [get_prompt(data_point, reason=reason, guide_sign=guide_sign, test=False) for data_point in valid_json]
    train_data = [tokenize(prompt, tokenizer, cutoff_len) for prompt in train_prompt]
    valid_data = [tokenize(prompt, tokenizer, cutoff_len) for prompt in valid_prompt]
    max_len = max([len(data['input_ids']) for data in train_data + valid_data])
    print(max_len)

    # print information
    print(f"train/valid [{len(train_data)}, {len(valid_data)}]")    
    # print(model)
    # for param in model.lm_head.parameters(): param.requires_grad = True
    # for param in model.base_model.model.model.embed_tokens.parameters(): param.requires_grad = True
    # for name, param in model.named_parameters():
    #     if param.requires_grad:
    #         print(name)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_param = sum(p.numel() for p in model.parameters())
    print(f"trainable params: {trainable_params:,d} || all params: {all_param:,d} || trainable%: {100 * trainable_params / all_param}")
    
    # from trainer_lm import AucTrainer
    trainer = transformers.Trainer(
        model=model,
        train_dataset=train_data,
        eval_dataset=valid_data,
        args=transformers.TrainingArguments(
            per_device_train_batch_size=micro_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            warmup_steps=20,    
            num_train_epochs=num_epochs,
            learning_rate=learning_rate,
            fp16=True, 
            logging_steps=20,
            optim="adamw_torch", 
            evaluation_strategy="steps",
            save_strategy="steps",
            eval_steps=eval_step,
            save_steps=eval_step,
            output_dir=output_dir,
            save_total_limit=4,
            load_best_model_at_end=True,
            # metric_for_best_model="eval_loss",
            ddp_find_unused_parameters=False if ddp else None,
            group_by_length=False,
            report_to=None,
        ),
        data_collator=transformers.DataCollatorForSeq2Seq(
            tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True
        ),
        preprocess_logits_for_metrics=preprocess_logits_for_metrics,
        callbacks = [EarlyStoppingCallback(early_stopping_patience=10)]
    )
    model.config.use_cache = False

    trainer.train()
    model.save_pretrained(output_dir)


import argparse
from datetime import datetime

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="paths and settings of exp")
    parser.add_argument('--base_model_path', type=str, default=None)
    parser.add_argument('--data_dir', type=str, default=None)
    parser.add_argument('--lora_save_dir', type=str, default=None)
    
    parser.add_argument('--reason', action='store_true', default=False)
    parser.add_argument('--guide_sign', action='store_true', default=False)
    args = parser.parse_args()
   
    print('=' * 50)
    current_time = datetime.now()
    print("[Start Time] ", current_time)
    conda_env = os.getenv('CONDA_DEFAULT_ENV')
    print("[Env] ", conda_env)
    print("[Setting] ", args)
    print('=' * 50)
        
    train(base_model=args.base_model_path,
          data_dir=args.data_dir,
          output_dir=args.lora_save_dir,
          seed=2025,
          # lora hyperparams
          lora_r=16,
          lora_alpha=8,
          lora_dropout=0.05,
          lora_target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
          # training hyperparams
          batch_size=64,
          micro_batch_size=8,  # 8 or 16
          num_epochs=2,
          learning_rate=1e-4,
          cutoff_len=730,
          eval_step=105,
          # ablation study
          reason=args.reason,
          guide_sign=args.guide_sign)

    current_time = datetime.now()
    print("[End Time] ", current_time)