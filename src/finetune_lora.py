import argparse
import inspect
import json
import os
import warnings
from datetime import datetime
from typing import List

import torch
import transformers
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, EarlyStoppingCallback

from utils import get_prompt, preprocess_logits_for_metrics, set_seed, tokenize

warnings.filterwarnings("ignore")


def train(
    base_model: str = "",
    data_dir: str = "",
    output_dir: str = "",
    seed: int = 2025,
    lora_r: int = 16,
    lora_alpha: int = 8,
    lora_dropout: float = 0.05,
    lora_target_modules: List[str] = None,
    batch_size: int = 64,
    micro_batch_size: int = 8,
    num_epochs: int = 2,
    learning_rate: float = 1e-4,
    cutoff_len: int = 730,
    eval_step: int = 105,
    reason: bool = True,
    guide_sign: bool = True,
):
    if lora_target_modules is None:
        lora_target_modules = ["q_proj", "v_proj", "k_proj", "o_proj"]

    set_seed(seed)
    os.makedirs(output_dir, exist_ok=True)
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
    model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    tokenizer.padding_side = "left"

    with open(os.path.join(data_dir, "train.json"), "r") as f:
        train_json = json.load(f)
    with open(os.path.join(data_dir, "valid.json"), "r") as f:
        valid_json = json.load(f)
    train_prompt = [
        get_prompt(data_point, reason=reason, guide_sign=guide_sign, test=False)
        for data_point in train_json
    ]
    valid_prompt = [
        get_prompt(data_point, reason=reason, guide_sign=guide_sign, test=False)
        for data_point in valid_json
    ]
    train_data = [tokenize(prompt, tokenizer, cutoff_len) for prompt in train_prompt]
    valid_data = [tokenize(prompt, tokenizer, cutoff_len) for prompt in valid_prompt]
    max_len = max(len(data["input_ids"]) for data in train_data + valid_data)
    print(f"max_tokenized_len: {max_len}")
    print(f"train/valid [{len(train_data)}, {len(valid_data)}]")

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_param = sum(p.numel() for p in model.parameters())
    print(
        f"trainable params: {trainable_params:,d} || all params: {all_param:,d} "
        f"|| trainable%: {100 * trainable_params / all_param:.4f}"
    )

    ta_params = inspect.signature(transformers.TrainingArguments.__init__).parameters
    eval_strategy_key = "eval_strategy" if "eval_strategy" in ta_params else "evaluation_strategy"
    ta_kwargs = {
        "per_device_train_batch_size": micro_batch_size,
        "per_device_eval_batch_size": micro_batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "warmup_steps": 20,
        "num_train_epochs": num_epochs,
        "learning_rate": learning_rate,
        "fp16": True,
        "logging_steps": 20,
        "optim": "adamw_torch",
        eval_strategy_key: "steps",
        "save_strategy": "steps",
        "eval_steps": eval_step,
        "save_steps": eval_step,
        "output_dir": output_dir,
        "save_total_limit": 4,
        "load_best_model_at_end": True,
        "ddp_find_unused_parameters": False if ddp else None,
        "group_by_length": False,
        "report_to": "none",
    }
    ta_kwargs = {k: v for k, v in ta_kwargs.items() if k in ta_params}

    trainer = transformers.Trainer(
        model=model,
        train_dataset=train_data,
        eval_dataset=valid_data,
        args=transformers.TrainingArguments(**ta_kwargs),
        data_collator=transformers.DataCollatorForSeq2Seq(
            tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True
        ),
        preprocess_logits_for_metrics=preprocess_logits_for_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=10)],
    )
    model.config.use_cache = False

    train_result = trainer.train()
    if int(os.environ.get("LOCAL_RANK", 0)) == 0:
        print(f"[Train Metrics] {train_result.metrics}")
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LoRA supervised fine-tuning for LaMP-Val")
    parser.add_argument("--base_model_path", type=str, required=True)
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--lora_save_dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--micro_batch_size", type=int, default=8)
    parser.add_argument("--num_epochs", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--cutoff_len", type=int, default=730)
    parser.add_argument("--eval_step", type=int, default=105)
    parser.add_argument("--reason", action="store_true", default=False)
    parser.add_argument("--guide_sign", action="store_true", default=False)
    args = parser.parse_args()

    print("=" * 50)
    print("[Start Time] ", datetime.now())
    print("[Env] ", os.getenv("CONDA_DEFAULT_ENV"))
    print("[Setting] ", args)
    print("=" * 50)

    train(
        base_model=args.base_model_path,
        data_dir=args.data_dir,
        output_dir=args.lora_save_dir,
        seed=args.seed,
        lora_r=16,
        lora_alpha=8,
        lora_dropout=0.05,
        lora_target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        batch_size=args.batch_size,
        micro_batch_size=args.micro_batch_size,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        cutoff_len=args.cutoff_len,
        eval_step=args.eval_step,
        reason=args.reason,
        guide_sign=args.guide_sign,
    )

    print("[End Time] ", datetime.now())
