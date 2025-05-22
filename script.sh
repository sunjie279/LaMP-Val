#!/bin/bash

# Change to the appropriate directory
repo_dir=""
output_path="model"
data_dir="data"

# Array of models to process
declare -A models
models["llama3"]="meta-llama/Meta-Llama-3-8B-Instruct"
models["mistral"]="mistralai/Mistral-7B-Instruct-v0.2"

python -u src/inference_lora.py --base_model mistral --base_model_path ${models["mistral"]} --lora_path $nas_path --guide_sign --data_dir $data_dir &&
python -u src/inference_lora.py --base_model llama3 --base_model_path ${models["llama3"]} --lora_path $nas_path --guide_sign --data_dir $data_dir 

