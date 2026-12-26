# LaMP-Val: Large Language Models Empower Personalized Valuation in Auction

This repository contains the official implementation and reproducibility logs for **LaMP-Val** (EMNLP 2025 Findings), a framework that integrates Large Language Models to incorporate personalized semantic preferences into users' valuation processes in auction scenarios.

## Overview

LaMP-Val addresses a critical gap in auction research by focusing on personalized valuation rather than bidding strategies alone. Our theoretical and empirical analysis demonstrates that valuation errors significantly impact overall utility — Gaussian valuation noise with \(\sigma = 0.01\) (1% of the value range) results in a 9.6% (approximately 10%) utility loss.

### Key Features

- **Personalized Valuation**: Captures individual user preferences from unstructured textual descriptions and reviews
- **LLM Integration**: Leverages LoRA fine-tuned open-source LLMs for local, privacy-preserving preference modeling
- **Novel Evaluation Metrics**: Introduces Personalized Utility (PU) and Personalized Value (PV)
- **End-to-End Pipeline**: Covers valuation noise simulation, LoRA fine-tuning, inference, and closed-loop Vickrey auction evaluation

## Installation

```bash
git clone https://github.com/sunjie279/LaMP-Val
cd LaMP-Val
pip install -r requirements.txt
```

## Dataset

Constructed from desensitized Epinions shopping reviews with LLM-driven rationale augmentation and consistency verification:
- **923** unique item types
- **23,065** total instances
- Approximate **6:1:3** split: **13,479** train (`data/train.json`), **2,071** validation (`data/valid.json`), **7,515** test (`data/test.json`)
- **30** diverse instruction templates (`data/instructions.json`)

## Usage

### End-to-End Reproduction Script

```bash
BASE_MODEL_PATH=/path/to/Mistral-7B-Instruct-v0.2 bash script.sh
```

### Step-by-Step Commands

1. **Preliminary Valuation Noise Simulation (Table 2)**:
```bash
for sigma in 0.0 0.01 0.1; do
  python -u src/noise_value.py --M 500 --N 20 --B 50 --lambda_upper_bound 1 --sigma ${sigma} --seed 2024
done
```

2. **LoRA Fine-Tuning (Table 6 Hyperparameters)**:
```bash
python -u src/finetune_lora.py \
  --base_model_path /path/to/Mistral-7B-Instruct-v0.2 \
  --data_dir data \
  --lora_save_dir outputs/lora-mistral-wR-wG \
  --seed 2025 --batch_size 64 --micro_batch_size 8 --num_epochs 2 \
  --learning_rate 1e-4 --cutoff_len 730 --eval_step 105 \
  --reason --guide_sign
```

3. **Inference (Fine-Tuned Zero-Shot or Baseline 1-Shot ICL)**:
```bash
# Fine-tuned LaMP-Val (zero-shot)
python -u src/inference_lora.py \
  --base_model mistral \
  --base_model_path /path/to/Mistral-7B-Instruct-v0.2 \
  --lora_path outputs/lora-mistral-wR-wG \
  --reason --guide_sign \
  --data_dir data --output_dir outputs/preds

# Baseline (1-shot ICL)
python -u src/inference_lora.py \
  --base_model mistral \
  --base_model_path /path/to/Mistral-7B-Instruct-v0.2 \
  --icl --reason --guide_sign \
  --data_dir data --output_dir outputs/preds
```

4. **Evaluation (Traditional Metrics + Personalized Auction Profit)**:
```bash
python -u src/compute_metric.py \
  --data_dir data --csv_dir outputs/preds \
  --Budget 100000 --item_num 900 --lambda_upper_bound 0.2
```

## Paper Results (Table 1)

| Model | PU ↑ | PV ↑ | Weighted F1 ↑ | MAE ↓ | RMSLE ↓ |
|-------|------|------|---------------|-------|---------|
| LLaMA | -1072 | 92787 | 0.6493 | 2251 | 2.6781 |
| Mistral | 1199 | 84231 | 0.6692 | 2463 | 2.5653 |
| GPT-3.5 | 2231 | 100680 | 0.8652 | 2431 | 2.1146 |
| GPT-4 | 896 | 79488 | 0.8784 | 2203 | 1.7756 |
| **LaMP-Val** | **5872** | **102004** | **0.9084** | **536** | **0.4818** |

## Reproducibility Logs (`repro_logs/`)

> **Note**: The logs in [`repro_logs/`](repro_logs/) are **re-reproduced** on local NVIDIA H20 GPUs (`torch 2.10`, `transformers 5.5.3`, `peft 0.18.1`, `Mistral-7B-Instruct-v0.2`, `fp16=True`, `mean_resizing=False`, `max_length=730`, `padding="max_length"`) using this repository's code and dataset. Each row is labeled by its executed CLI flags (`--reason`, `--guide_sign`); minor numerical variations relative to the paper tables reflect hardware/framework versions, decoding stochasticity (`temperature=0.02`), and max-value tie ordering in auction evaluation. Closed-source API baselines (`GPT-3.5`, `GPT-4`) can be evaluated separately via `src/baseline_api.py` with user-supplied OpenAI API credentials.

| Setting | Source | PU (`100K, 900`) ↑ | PV (`100K, 900`) ↑ | Weighted F1 ↑ | MAE ↓ | RMSLE ↓ |
|---------|--------|-------------------:|-------------------:|--------------:|------:|--------:|
| Table 2 Noise Sim (`σ=0 / 0.01 / 0.1`) | Paper / Re-Reproduced | `0.4385 / 0.3964 / -0.6659` | — | — | — | Exact match |
| Mistral (1-shot ICL) | Re-Reproduced | `151` | `82593` | `0.6612` | `2579.69` | `2.5394` |
| **LaMP-Val (`--reason --guide_sign`)** | **Re-Reproduced** | **`6310`** | **`99676`** | **`0.8820`** | **`549.34`** | **`0.4870`** |
| LaMP-Val (`--guide_sign`, w/o R) | Re-Reproduced | `6100` | `100275` | `0.9072` | `544.74` | `0.4804` |
| LaMP-Val (`--reason`, w/o G) | Re-Reproduced | `6225` | `104260` | `0.8800` | `527.66` | `0.4568` |

Verify all re-reproduced metrics directly from the included prediction CSVs in 2 seconds:

```bash
python src/compute_metric.py --data_dir data --csv_dir repro_logs/eval_csvs --Budget 100000 --item_num 900
```

See [`repro_logs/README.md`](repro_logs/README.md) for sanitized training/evaluation logs, full budget/item sweeps (`100K/1M × 600/900`), and SHA256 checksums (`repro_logs/SHA256SUMS.txt`).

## Citation

```bibtex
@inproceedings{sun2025lamp,
  title={LaMP-Val: Large Language Models Empower Personalized Valuation in Auction},
  author={Sun, Jie and Zhang, Tianyu and Jiang, Houcheng and Huang, Kexin and Shu, Xiang and Zhu, Zhibo and Ma, Lintao and Lu, Xingyu and Zhou, Jun and Wu, Junkang and Luo, Chi and Zhang, An and Wu, Jiancan and Wang, Xiang},
  booktitle={Findings of the Association for Computational Linguistics: EMNLP 2025},
  year={2025}
}
```

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

## Acknowledgments

This research is supported by the National Natural Science Foundation of China (92270114, 62302321).
