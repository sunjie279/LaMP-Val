# Reproducibility Logs (`Re-Reproduced` on Local GPUs, `fp16 + mean_resizing=False`)

> **Important Disclosure**: Historical logs from the original paper run were not archived in the initial repository. All logs in this directory were **freshly re-reproduced** on 2026-12-26 using local NVIDIA H20 (96GB) GPUs (`torch 2.10.0+cu129`, `transformers 5.5.3`, `peft 0.18.1`, `mistralai/Mistral-7B-Instruct-v0.2`, `fp16=True`, `mean_resizing=False`, `max_length=730`, `padding="max_length"`, effective `batch_size=64` via 4-GPU DDP) and this repository's exact dataset (`data/`). Internal filesystem paths and NCCL host lines have been sanitized without altering any loss, prediction, or metric values.

## Contents

- `tier1_noise_simulation.log`: Exact 4-decimal reproduction of Table 2 (`0.4385 / 0.3964 / -0.6659`).
- `train_logs_sanitized/`: Complete sanitized LoRA training logs (healthy `eval_loss` convergence `0.657–0.724`, trainable parameter count `13,631,488 / 7,255,371,776 = 0.1879%`, 4-GPU DDP runtime ~30 min) for `LaMP-Val (Mistral wR+wG)` and both Mistral ablations (`woR+wG`, `wR+woG`).
- `eval_logs_sanitized/`: Sanitized inference parse summaries and metric calculation stdout logs.
- `eval_csvs/`: Structured per-sample test predictions (`7,515` samples × 4 settings) enabling instant 2-second metric verification.
- `eval_results.csv` & `summary.json`: Consolidated metrics across all 4 `(Budget × #items)` auction settings (`100K/1M × 600/900`).
- `RAW_OUTPUTS_SHA256.txt`: SHA256 hashes of the full raw JSON generation archives.
- `SHA256SUMS.txt`: Checksums for all files in `repro_logs/`.

## Quick Verification (< 2 seconds)

```bash
# Verify file integrity
(cd repro_logs && sha256sum -c SHA256SUMS.txt)

# Recompute all metrics directly from eval_csvs/
python src/compute_metric.py --data_dir data --csv_dir repro_logs/eval_csvs --Budget 100000 --item_num 900 --lambda_upper_bound 0.2
```

## Scope

- **Included (`Re-Reproduced`)**: Table 2 simulation (`noise_value.py`), Table 1 & 3 `Mistral` 1-shot ICL baseline (`F1=0.6612`, `MAE=2579.69`, `RMSLE=2.5394`), Table 1/3/4 `LaMP-Val (Mistral, --reason --guide_sign)`, and Mistral ablations (`--guide_sign` / `woR+wG` and `--reason` / `wR+woG`), each labeled by its executed CLI flags.
- **Additional Settings**: Closed-source API baselines (`GPT-3.5`, `GPT-4`) can be run via `src/baseline_api.py` with user-supplied OpenAI credentials; `LLaMA-3-8B-Instruct` runs follow the same `src/finetune_lora.py` and `src/inference_lora.py` entry points with `--base_model llama3`.
