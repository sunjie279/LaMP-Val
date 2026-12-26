import json
import os
from openai import OpenAI
from tqdm import tqdm
from utils import get_prompt_api, set_seed

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY", ""),
    base_url=os.getenv("OPENAI_BASE_URL", None),
)
temperature = 0


def get_response(system_prompt, user_prompt, model, temperature):
    chat_completion = client.chat.completions.create(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        model=model,
        temperature=temperature,
    )
    return chat_completion.choices[0].message.content


if __name__ == "__main__":
    data_dir = "data"
    models = ["gpt-3.5-turbo-0613", "gpt-4"]
    seed = 2024
    set_seed(seed)

    with open(os.path.join(data_dir, "valid.json"), "r") as file:
        valid_json = json.load(file)
    with open(os.path.join(data_dir, "test.json"), "r") as file:
        test_json = json.load(file)

    for model in models:
        num = len(test_json)
        for idx in tqdm(range(num)):
            sys_prompt, user_prompt = get_prompt_api(valid_json, test_json, idx)
            response = get_response(
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                model=model,
                temperature=temperature,
            )
            test_json[idx][model] = response
    with open(os.path.join(data_dir, "test-baseline-api.json"), "w") as file:
        json.dump(test_json, file, indent=4)
