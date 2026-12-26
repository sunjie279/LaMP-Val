import argparse
import json
import os
from datetime import datetime

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils import inference, process_json_file_to_dataframe, set_seed

torch.set_num_threads(1)
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

if torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inference script for LaMP-Val and open-source baselines")
    parser.add_argument("--base_model", type=str, default="mistral")
    parser.add_argument("--base_model_path", type=str, required=True)
    parser.add_argument("--lora_path", type=str, default=None)
    parser.add_argument("--reason", action="store_true", default=False)
    parser.add_argument("--guide_sign", action="store_true", default=False)
    parser.add_argument("--icl", action="store_true", default=False, help="Enable one-shot ICL baseline mode")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2024)
    args = parser.parse_args()

    output_dir = args.output_dir or args.data_dir
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 50)
    print("[Start Time] ", datetime.now())
    print("[Env] ", os.getenv("CONDA_DEFAULT_ENV"))
    print("[Setting] ", args)
    print("=" * 50)
    set_seed(args.seed)

    lora_weights = args.lora_path if args.lora_path else None
    suffix = "" if lora_weights else ("-icl-baseline" if args.icl else "-zeroshot-baseline")
    model_name = (
        f"LaMP-Val-{args.base_model}-"
        f"{'wR' if args.reason else 'woR'}-"
        f"{'wG' if args.guide_sign else 'woG'}{suffix}"
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model_path, torch_dtype=torch.float16
    ).to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model_path)
    tokenizer.add_special_tokens({"pad_token": "<pad>"})
    tokenizer.pad_token = "<pad>"
    tokenizer.padding_side = "left"
    model.resize_token_embeddings(len(tokenizer), mean_resizing=False)

    if lora_weights:
        model = PeftModel.from_pretrained(model, lora_weights, torch_dtype=torch.float16)
    model.half()
    model.eval()

    valid_json = None
    if args.icl:
        with open(os.path.join(args.data_dir, "valid.json"), "r") as f:
            valid_json = json.load(f)
    with open(os.path.join(args.data_dir, "test.json"), "r") as f:
        test_json = json.load(f)

    test_output_json = inference(
        valid_json,
        test_json,
        model,
        model_name,
        tokenizer,
        args.reason,
        args.guide_sign,
        device,
        batch_size=args.batch_size,
    )
    out_json_path = os.path.join(output_dir, f"test-{model_name}.json")
    with open(out_json_path, "w") as f:
        json.dump(test_output_json, f, indent=4)

    df = process_json_file_to_dataframe(
        out_json_path, model_name, guide_sign=args.guide_sign
    )
    out_csv_path = os.path.join(output_dir, f"test-{model_name}.csv")
    df.to_csv(out_csv_path, index=False)

    print(f"[Saved] {out_json_path}")
    print(f"[Saved] {out_csv_path}")
    print("[End Time] ", datetime.now())
