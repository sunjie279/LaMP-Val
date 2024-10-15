import random
import re
import numpy as np
import torch
from transformers import GenerationConfig
from tqdm import tqdm
from torch.nn.functional import cross_entropy
    

def get_prompt_api(icl_data, ques_data, i, reason=True, guide_sign=True):
    
    random_integers = [random.randint(0,len(icl_data)-1) for _ in range(1)]
    guide_sign_apd = "You must use '#' and '$' before your bidding decision and value, respectively. And make sure the sentence is semantically complete and clear after removing '#', and '$'. " if guide_sign else ''
    
    if reason:
        if guide_sign:
            sys_prompt = f""" "system": "{ques_data[i]['instruction']} {guide_sign_apd}" Here are the examples:
{{,
"user": "{icl_data[random_integers[0]]['input']}",
"assistant": "{icl_data[random_integers[0]]['output']}"}}
"""
        else:
            sys_prompt = f""" "system": "{ques_data[i]['instruction']}" Here are the examples:
{{,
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
"assistant": // Expected to fill in the value and bidding."""
    
    return sys_prompt, user_prompt


def get_prompt_icl(icl_data, ques_data, i, reason=True, guide_sign=True): # for llama baseline inference
    random_integers = [random.randint(0,len(icl_data)-1) for _ in range(1)]
    guide_sign_apd = "You must use '#' and '$' before your bidding decision and value, respectively. And make sure the sentence is semantically complete and clear after removing '#', and '$'." if guide_sign else ''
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


def get_prompt(data_point, reason=True, guide_sign=True, test=False):  # for llama tuning and inference
    append = "You must use '#' and '$' before your bidding decision and value, respectively. And make sure the sentence is semantically complete and clear after removing '#', and '$'. " if guide_sign else ""
    instruct = "And you should respond in only one sentence no more than 30 words. "
    if reason:
        if guide_sign:
            output = '' if test else data_point["output"]
        else:
            output = '' if test else data_point["output"].replace('$', '').replace('#', '')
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
        # padding="longest",
        padding="max_length",
        return_tensors=None,
    )
    tokenized_prompt["labels"] = tokenized_prompt["input_ids"].copy()
    return tokenized_prompt
    

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # If you are using multi-GPU.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Random seed set to: {seed}")
    
    
def inference(valid_json, test_json, model, model_name, tokenizer, reason, guide_sign, device):
    num = len(test_json)
    batch_size = 32
    num_batches = (num + batch_size - 1) // batch_size
    for batch_idx in tqdm(range(num_batches)):
        start_idx = batch_idx * batch_size
        end_idx = min(start_idx + batch_size, num)   
        batch_prompts = []
        for idx in range(start_idx, end_idx):
            if valid_json:  # icl inference
                prompt = get_prompt_icl(valid_json, test_json, idx, reason=reason, guide_sign=guide_sign)
            else:           # inference after tuning
                prompt = get_prompt(test_json[idx], reason=reason, guide_sign=guide_sign, test=True)
            batch_prompts.append(prompt)
        input_ids = tokenizer(batch_prompts, 
                              truncation=True,
                              max_length=730,
                              padding="max_length",
                              return_tensors="pt",
                              ).to(device)
        generation_config = GenerationConfig(temperature=0.02, do_sample=True, top_p=0.9, top_k=40)
        generation_output = model.generate(**input_ids, generation_config=generation_config, eos_token_id=tokenizer.eos_token_id, return_dict_in_generate=True, output_scores=True, max_new_tokens=100)
        s = generation_output.sequences
        decoded_outputs = tokenizer.batch_decode(s, skip_special_tokens=True)
        # print(decoded_outputs)
        for idx, decoded_output in enumerate(decoded_outputs):
            if valid_json:  # icl inference
                lines = decoded_output.split('\n')
                for line in lines:
                    if '"output": ' in line.lower():
                        ans = line.strip()
                matches = re.findall(r'"([^"]*)"', ans)
                test_json[start_idx + idx][model_name] = matches[-1]
            else:            # inference after tuning
                test_json[start_idx + idx][model_name] = decoded_output.split('Response:\n')[-1]
    return test_json


import pandas as pd
import json
import re

def extract_product_names(text):
    pattern = r"The item is ([^\.]+)\."
    product_names = re.findall(pattern, text)
    return product_names[0]

def process_json_file_to_dataframe(file_path, model_name, guide_sign=True):
    """
    Process JSON data from a file to extract and structure into a pandas DataFrame. This version
    assumes the JSON data is a list of dictionaries.

    Parameters:
        file_path (str): Path to the JSON file containing the data.

    Returns:
        DataFrame: A pandas DataFrame with structured bid data.
    """
    # Load the JSON data from a file
    with open(file_path, 'r') as file:
        data_list = json.load(file)  # Assuming the JSON structure is a list of dictionaries

    # Prepare lists to collect data
    item_names = []
    biddings = []
    values = []
    bidding_preds = []
    value_preds = []
    
    # Iterate over each item in the data list
    for data_dict in data_list:
        item_name = extract_product_names(data_dict["input"])
        bidding = data_dict["bidding"]
        value = data_dict["value"]
        text = data_dict[model_name]

        # Extract bidding decision
        bid_text = re.search(r"#(\w+)", text).group(1) if (guide_sign and re.search(r"#(\w+)", text)) else text
        
        # Determine bidding prediction
        if 'yes' in bid_text.lower():
            bidding_pred = 'YES'
        elif 'no_' in bid_text:
            bidding_pred = 'NO'
        elif 'no bid' in bid_text:
            bidding_pred = 'NO'
        elif 'not bid' in bid_text:
            bidding_pred = 'NO'
        elif 'NO' in bid_text:
            bidding_pred = 'NO'
        else:
            # print(f"[No Bidding Found] {text}")
            bidding_pred = 'YES'
        
        # Extract the first valuation using regex
        value_text = text.replace(',', '').replace("'", '')
        if re.search(r"\$(\d+)", value_text):
            first_valuation = re.search(r"\$(\d+)", value_text)
            value_pred = float(first_valuation.group(1))
        elif re.search(r"at (\d+)", value_text):
            first_valuation = re.search(r"at (\d+)", value_text)
            value_pred = float(first_valuation.group(1))
        elif re.search(r"\$ (\d+)", value_text):
            first_valuation = re.search(r"\$ (\d+)", value_text)
            value_pred = float(first_valuation.group(1))
        elif re.search(r"\#(\d+)", value_text):
            first_valuation = re.search(r"\#(\d+)", value_text)
            value_pred = float(first_valuation.group(1))
        elif re.search(r"\# (\d+)", value_text):
            first_valuation = re.search(r"\# (\d+)", value_text)
            value_pred = float(first_valuation.group(1))
        else:
            print(f"[No Valuation Found] {text}")
            value_pred = float(random.randint(1, 100))
            bidding_pred = 'NO'
        
        # Collect data
        item_names.append(item_name)
        biddings.append(bidding)
        values.append(int(value))
        bidding_preds.append(bidding_pred)
        value_preds.append(int(value_pred))

    # Create a DataFrame
    df = pd.DataFrame({
        "item_name": item_names,
        "bidding": biddings,
        "value": values,
        "bidding_pred": bidding_preds,
        "value_pred": value_preds
    })

    return df



def individual_adaptive_pacing(M, B, lambda_upper_bound, values, other_highest_bids):
    
    epsilon = 1 / np.sqrt(M)
    rho = B / M
    lambda_m = lambda_upper_bound  # Start with lambda in the middle of its range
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