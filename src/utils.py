import json
import random
import re
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import GenerationConfig


def preprocess_logits_for_metrics(logits, labels):
    if isinstance(logits, tuple):
        logits = logits[0]
    return logits.argmax(dim=-1)


def get_prompt_api(icl_data, ques_data, i, reason=True, guide_sign=True):
    random_integers = [random.randint(0, len(icl_data) - 1) for _ in range(1)]
    guide_sign_apd = (
        "You must use '#' and '$' before your bidding decision and value, respectively. "
        "And make sure the sentence is semantically complete and clear after removing '#', and '$'. "
        if guide_sign
        else ""
    )

    if reason:
        if guide_sign:
            sys_prompt = f""" "system": "{ques_data[i]['instruction']} {guide_sign_apd}" Here are the examples:
{{
"user": "{icl_data[random_integers[0]]['input']}",
"assistant": "{icl_data[random_integers[0]]['output']}"}}
"""
        else:
            sys_prompt = f""" "system": "{ques_data[i]['instruction']}" Here are the examples:
{{
"user": "{icl_data[random_integers[0]]['input']}",
"assistant": "{icl_data[random_integers[0]]['output'].replace('$', '').replace('#', '')}"}}
"""
    else:
        if guide_sign:
            sys_prompt = f""" "{ques_data[i]['instruction']} {guide_sign_apd}" Here are the examples:
{{"user": "{icl_data[random_integers[0]]['input']}",
"assistant": "The bidder value it at ${icl_data[random_integers[0]]['value']}, #{icl_data[random_integers[0]]['bidding']} to bid."}}
"""
        else:
            sys_prompt = f""" "{ques_data[i]['instruction']}" Here are the examples:
{{"user": "{icl_data[random_integers[0]]['input']}",
"assistant": "The bidder value it at {icl_data[random_integers[0]]['value']}, {icl_data[random_integers[0]]['bidding']} to bid."}}
"""
    user_prompt = f"""
"user": {ques_data[i]['input'] + guide_sign_apd},
"assistant":"""

    return sys_prompt, user_prompt


def get_prompt_icl(icl_data, ques_data, i, reason=True, guide_sign=True):
    """Build one-shot in-context learning prompt for open-source baseline inference."""
    random_integers = [random.randint(0, len(icl_data) - 1) for _ in range(1)]
    guide_sign_apd = (
        "You must use '#' and '$' before your bidding decision and value, respectively. "
        "And make sure the sentence is semantically complete and clear after removing '#', and '$'."
        if guide_sign
        else ""
    )
    if reason:
        if guide_sign:
            sys_prompt = f""" "{ques_data[i]['instruction']} {guide_sign_apd}" Here are the examples:
{{"input": "{icl_data[random_integers[0]]['input']}",
"output": "{icl_data[random_integers[0]]['output']}"}}
"""
        else:
            sys_prompt = f""" "{ques_data[i]['instruction']}" Here are the examples:
{{"input": "{icl_data[random_integers[0]]['input']}",
"output": "{icl_data[random_integers[0]]['output'].replace('$', '').replace('#', '')}"}}
"""
    else:
        if guide_sign:
            sys_prompt = f""" "{ques_data[i]['instruction']} {guide_sign_apd}" Here are the examples:
{{"input": "{icl_data[random_integers[0]]['input']}",
"output": "The bidder value it at ${icl_data[random_integers[0]]['value']}, #{icl_data[random_integers[0]]['bidding']} to bid."}}
"""
        else:
            sys_prompt = f""" "{ques_data[i]['instruction']}" Here are the examples:
{{"input": "{icl_data[random_integers[0]]['input']}",
"output": "The bidder value it at {icl_data[random_integers[0]]['value']}, {icl_data[random_integers[0]]['bidding']} to bid."}}
"""
    user_prompt = f"""
"input": {ques_data[i]['input']},
"output":"""

    return sys_prompt + user_prompt


def get_prompt(data_point, reason=True, guide_sign=True, test=False):
    """Build supervised fine-tuning or zero-shot inference prompt."""
    append = (
        "You must use '#' and '$' before your bidding decision and value, respectively. "
        "And make sure the sentence is semantically complete and clear after removing '#', and '$'. "
        if guide_sign
        else ""
    )
    instruct = "And you should respond in only one sentence no more than 30 words. "
    if reason:
        if guide_sign:
            output = "" if test else data_point["output"]
        else:
            output = "" if test else data_point["output"].replace("$", "").replace("#", "")
    else:
        if guide_sign:
            output = f"The bidder value it at ${data_point['value']}, #{data_point['bidding']} to bid. "
        else:
            output = f"The bidder value it at {data_point['value']}, {data_point['bidding']} to bid. "

    return f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{data_point["instruction"] + append + instruct}

### Input:
{data_point["input"]}

### Response:
{'' if test else output}"""


def tokenize(prompt, tokenizer, cutoff_len):
    tokenized_prompt = tokenizer(
        prompt,
        truncation=True,
        max_length=cutoff_len,
        padding="max_length",
        return_tensors=None,
    )
    tokenized_prompt["labels"] = tokenized_prompt["input_ids"].copy()
    return tokenized_prompt


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Random seed set to: {seed}")


@torch.inference_mode()
def inference(
    valid_json,
    test_json,
    model,
    model_name,
    tokenizer,
    reason,
    guide_sign,
    device,
    batch_size=32,
):
    num = len(test_json)
    num_batches = (num + batch_size - 1) // batch_size
    generation_config = GenerationConfig(
        temperature=0.02,
        do_sample=True,
        top_p=0.9,
        top_k=40,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    for batch_idx in tqdm(range(num_batches)):
        start_idx = batch_idx * batch_size
        end_idx = min(start_idx + batch_size, num)
        batch_prompts = []
        for idx in range(start_idx, end_idx):
            if valid_json:
                prompt = get_prompt_icl(
                    valid_json, test_json, idx, reason=reason, guide_sign=guide_sign
                )
            else:
                prompt = get_prompt(
                    test_json[idx], reason=reason, guide_sign=guide_sign, test=True
                )
            batch_prompts.append(prompt)
        input_ids = tokenizer(
            batch_prompts,
            truncation=True,
            max_length=730,
            padding="max_length",
            return_tensors="pt",
        ).to(device)
        prompt_len = input_ids["input_ids"].shape[1]
        generation_output = model.generate(
            **input_ids,
            generation_config=generation_config,
            max_new_tokens=100,
        )
        new_tokens = generation_output[:, prompt_len:]
        decoded_outputs = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        for idx, decoded_output in enumerate(decoded_outputs):
            if valid_json:
                first_line = decoded_output.strip().split("\n")[0].strip()
                matches = re.findall(r'"([^"]*)"', first_line)
                test_json[start_idx + idx][model_name] = (
                    matches[0] if matches else first_line
                )
            else:
                test_json[start_idx + idx][model_name] = decoded_output.strip()
    return test_json


def extract_product_names(text):
    pattern = r"The item is ([^\.]+)\."
    product_names = re.findall(pattern, text)
    return product_names[0]


def process_json_file_to_dataframe(file_path, model_name, guide_sign=True):
    """Extract structured bidding decisions and valuations from generated JSON outputs."""
    with open(file_path, "r") as file:
        data_list = json.load(file)

    item_names = []
    biddings = []
    values = []
    bidding_preds = []
    value_preds = []
    no_val_count = 0

    for data_dict in data_list:
        item_name = extract_product_names(data_dict["input"])
        bidding = data_dict["bidding"]
        value = data_dict["value"]
        text = str(data_dict[model_name])

        bid_match = re.search(r"#(\w+)", text) if guide_sign else None
        bid_text = bid_match.group(1) if bid_match else text

        if "yes" in bid_text.lower():
            bidding_pred = "YES"
        elif "no_" in bid_text:
            bidding_pred = "NO"
        elif "no bid" in bid_text.lower():
            bidding_pred = "NO"
        elif "not bid" in bid_text.lower():
            bidding_pred = "NO"
        elif "NO" in bid_text:
            bidding_pred = "NO"
        else:
            bidding_pred = "YES"

        value_text = text.replace(",", "").replace("'", "")
        if re.search(r"\$(\d+)", value_text):
            value_pred = float(re.search(r"\$(\d+)", value_text).group(1))
        elif re.search(r"at (\d+)", value_text):
            value_pred = float(re.search(r"at (\d+)", value_text).group(1))
        elif re.search(r"\$ (\d+)", value_text):
            value_pred = float(re.search(r"\$ (\d+)", value_text).group(1))
        elif re.search(r"\#(\d+)", value_text):
            value_pred = float(re.search(r"\#(\d+)", value_text).group(1))
        elif re.search(r"\# (\d+)", value_text):
            value_pred = float(re.search(r"\# (\d+)", value_text).group(1))
        else:
            no_val_count += 1
            value_pred = float(random.randint(1, 100))
            bidding_pred = "NO"

        item_names.append(item_name)
        biddings.append(bidding)
        values.append(int(float(value)))
        bidding_preds.append(bidding_pred)
        value_preds.append(int(value_pred))

    print(
        f"[Parse Summary] model={model_name}, total={len(data_list)}, "
        f"no_valuation_fallback={no_val_count} ({100.0 * no_val_count / max(len(data_list), 1):.2f}%)"
    )

    df = pd.DataFrame(
        {
            "item_name": item_names,
            "bidding": biddings,
            "value": values,
            "bidding_pred": bidding_preds,
            "value_pred": value_preds,
        }
    )

    return df


def individual_adaptive_pacing(M, B, lambda_upper_bound, values, other_highest_bids):
    epsilon = 1 / np.sqrt(M)
    rho = B / M
    lambda_m = lambda_upper_bound
    remaining_budget = B

    wins = []
    paids = []

    for m in range(M):
        bid_m = min(values[m] / (1 + lambda_m), remaining_budget)
        win = int(bid_m >= other_highest_bids[m])
        paid = win * other_highest_bids[m]
        remaining_budget -= paid
        lambda_m = np.clip(lambda_m - epsilon * (rho - paid), 0, lambda_upper_bound)

        wins.append(win)
        paids.append(paid)

    return np.array(wins), np.array(paids)
