import os
# os.environ['CUDA_VISIBLE_DEVICES'] = '6'
import torch
torch.set_num_threads(1)
import json
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from utils import inference, set_seed, process_json_file_to_dataframe

if torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"
try:
    if torch.backends.mps.is_available():
        device = "mps"
except:
    pass


import argparse
from datetime import datetime

if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description="paths and settings of exp")
    parser.add_argument('--base_model', type=str, default="llama3")
    parser.add_argument('--base_model_path', type=str, default=None)
    parser.add_argument('--lora_path', type=str, default=None)
    parser.add_argument('--reason', action='store_true', default=False)
    parser.add_argument('--guide_sign', action='store_true', default=False)
    parser.add_argument('--data_dir', type=str, default=None)
    parser.add_argument('--seed', type=int, default=2024)
    args = parser.parse_args()
    
    print('=' * 50)
    current_time = datetime.now()
    print("[Start Time] ", current_time)
    conda_env = os.getenv('CONDA_DEFAULT_ENV')
    print("[Env] ", conda_env)
    print("[Setting] ", args)
    print('=' * 50)
    set_seed(args.seed)
    
    lora_weights = os.path.join(args.lora_path, f"{args.base_model}{'' if args.reason else '-woR'}{'' if args.guide_sign else '-woG'}-1009/checkpoint-420") if args.lora_path else None
    model_name = f"SPVA-{args.base_model}-{'wR' if args.reason else 'woR'}-{'wG' if args.guide_sign else 'woG'}{'' if lora_weights else '-baseline'}"

    model = AutoModelForCausalLM.from_pretrained(args.base_model_path, torch_dtype=torch.float16).to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model_path)
    tokenizer.add_special_tokens({"pad_token": "<pad>"})
    tokenizer.pad_token = "<pad>"
    tokenizer.padding_side = "left"
    model.resize_token_embeddings(len(tokenizer))
    
    if lora_weights:
        model = PeftModel.from_pretrained(model, lora_weights, torch_dtype=torch.float16)
    model.half()
    model.eval()
    
    with open(os.path.join(args.data_dir, 'test.json'), 'r') as f:
        test_json = json.load(f)
    test_output_json = inference(None, test_json, model, model_name, tokenizer, args.reason, args.guide_sign, device)
    with open(os.path.join(args.data_dir, f"test-{model_name}.json"), "w") as f:
        json.dump(test_output_json, f, indent=4)
        
    df = process_json_file_to_dataframe(os.path.join(args.data_dir, f"test-{model_name}.json"), model_name)
    df.to_csv(os.path.join(args.data_dir, f"test-{model_name}.csv"), index=False)
    
    current_time = datetime.now()
    print("[End Time] ", current_time)


