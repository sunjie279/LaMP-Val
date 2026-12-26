#!/bin/bash
set -euo pipefail

BASE_MODEL_NAME="${BASE_MODEL_NAME:-mistral}"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-mistralai/Mistral-7B-Instruct-v0.2}"
DATA_DIR="${DATA_DIR:-data}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs}"
LORA_SAVE_DIR="${OUTPUT_DIR}/lora-${BASE_MODEL_NAME}-wR-wG"
PRED_DIR="${OUTPUT_DIR}/preds"

mkdir -p "${LORA_SAVE_DIR}" "${PRED_DIR}"

echo "=== Step 1: Preliminary Valuation Noise Simulation (Table 2) ==="
for sigma in 0.0 0.01 0.1; do
    python -u src/noise_value.py --M 500 --N 20 --B 50 --lambda_upper_bound 1 --sigma "${sigma}" --seed 2024
done

echo "=== Step 2: One-shot ICL Baseline Inference (Table 1 & Table 3) ==="
python -u src/inference_lora.py \
    --base_model "${BASE_MODEL_NAME}" \
    --base_model_path "${BASE_MODEL_PATH}" \
    --icl \
    --reason \
    --guide_sign \
    --data_dir "${DATA_DIR}" \
    --output_dir "${PRED_DIR}"

echo "=== Step 3: LaMP-Val LoRA Fine-tuning ==="
python -u src/finetune_lora.py \
    --base_model_path "${BASE_MODEL_PATH}" \
    --data_dir "${DATA_DIR}" \
    --lora_save_dir "${LORA_SAVE_DIR}" \
    --reason \
    --guide_sign

echo "=== Step 4: LaMP-Val Zero-shot Inference ==="
python -u src/inference_lora.py \
    --base_model "${BASE_MODEL_NAME}" \
    --base_model_path "${BASE_MODEL_PATH}" \
    --lora_path "${LORA_SAVE_DIR}" \
    --reason \
    --guide_sign \
    --data_dir "${DATA_DIR}" \
    --output_dir "${PRED_DIR}"

echo "=== Step 5: Compute Traditional & Personalized Auction Metrics ==="
for budget in 100000 1000000; do
    for item_num in 600 900; do
        python -u src/compute_metric.py \
            --data_dir "${DATA_DIR}" \
            --csv_dir "${PRED_DIR}" \
            --Budget "${budget}" \
            --item_num "${item_num}" \
            --lambda_upper_bound 0.2
    done
done
