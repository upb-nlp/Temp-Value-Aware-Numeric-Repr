import os
from dotenv import load_dotenv
load_dotenv(dotenv_path="env_variables.txt")
import torch
import json
from transformers import AutoTokenizer, AutoConfig, GenerationConfig, AutoModelForCausalLM
from tqdm import tqdm
from numerologic_tokenizer_utils import redo_string_numerologic

PROJECT_FOLDER = "Num-Value-Model"
MODEL_NAME = "best_model_numbercookbook_up_to_7_numerologicc"
CONFIG_FOLDER = f"{PROJECT_FOLDER}/config_custom_gpt2"
DEVICE = "cuda"

hf_token = os.environ["HF_TOKEN"]

tokenizer = AutoTokenizer.from_pretrained(f"{PROJECT_FOLDER}/tokenizer_custom", token=hf_token, padding_side="left")
tokenizer.add_tokens(["<sn>", "<mn>", "<en>"])

config = AutoConfig.from_pretrained(CONFIG_FOLDER, token=hf_token)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, config=config, token=hf_token)
model = model.to(DEVICE)
model.eval()


dataset = json.load(open(f"{PROJECT_FOLDER}/parquet_datasets/test.json", "r"))

generation_config = GenerationConfig(
        max_new_tokens=500,
        do_sample=False,
        num_return_sequences=1,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

for key in dataset:
    my_keys = list(dataset[key].keys())
    for digit_key in my_keys:
        if int(digit_key) > 8:
            del dataset[key][digit_key]

BATCH_SIZE = 16
for key in tqdm(dataset, desc="Processing tasks"):
    for digit_key in tqdm(dataset[key], desc=f"Processing {key}"):
        results = []
        for i in range(0, len(dataset[key][digit_key]), BATCH_SIZE):
            end_idx = min(i + BATCH_SIZE, len(dataset[key][digit_key]))

            texts = [redo_string_numerologic(f"<|bos|> {data['problem']} =") for data in dataset[key][digit_key][i:end_idx]]
            inputs = tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True
            )
            del inputs['token_type_ids']

            # Generate
            for k in inputs:
                inputs[k] = inputs[k].to(DEVICE)
            with torch.no_grad():
                generated_ids = model.generate(
                    **inputs,
                    generation_config=generation_config,
                )

            generated_ids = [
                    output_ids[len(input_ids):] for input_ids, output_ids in zip(inputs['input_ids'], generated_ids)
                ]
            
            result = tokenizer.batch_decode(generated_ids)

            results += result
        for data, result in zip(dataset[key][digit_key], results):
            data['model_generated_solution'] = result.strip()
json.dump(dataset, open(f"{PROJECT_FOLDER}/test_curriculum_{MODEL_NAME}.json", "w"), indent=4)
