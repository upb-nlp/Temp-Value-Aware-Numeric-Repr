import os
from dotenv import load_dotenv
load_dotenv(dotenv_path="env_variables.txt")
from collections import OrderedDict
import torch
from safetensors import safe_open
import json
from transformers import AutoTokenizer, AutoModel, AutoConfig, GenerationConfig
from num_value_model import NumValueModelForCausalLM, NumValueTokenizer
from tqdm import tqdm
from custom_data_collators import NumValueDataCollator

PROJECT_FOLDER = "Num-Value-Model"
MODEL_NAME = "best_model_numbercookbook_up_to_7_num_value_rnn"
CONFIG_FOLDER = f"{PROJECT_FOLDER}/config_custom_gpt2"
DEVICE = "cuda"

hf_token = os.environ["HF_TOKEN"]

tokenizer = AutoTokenizer.from_pretrained(f"{PROJECT_FOLDER}/tokenizer_custom", token=hf_token, padding_side="left")

config_dict = json.load(open(f"{CONFIG_FOLDER}/config.json", "r"))

# Wrap in NumValueTokenizer
tokenizer = NumValueTokenizer(tokenizer, model_config_dict=config_dict)

config = AutoConfig.from_pretrained(CONFIG_FOLDER, token=hf_token, attn_implementation="eager")
base_model = AutoModel.from_config(config)

# Wrap in num value model
model = NumValueModelForCausalLM(base_model, tokenizer.num_token_id)

# ------------------------------ load weights ---------------------------------
state_dict = OrderedDict()
weight_files = [
    f"{MODEL_NAME}/model.safetensors"
]

for file in weight_files:
    with safe_open(file, framework="pt") as f:
        for key in f.keys():
            state_dict[key] = f.get_tensor(key)

model.load_state_dict(state_dict)

model = model.to(DEVICE)
model.eval()


dataset = json.load(open(f"{PROJECT_FOLDER}/parquet_datasets/test.json", "r"))

generation_config = GenerationConfig(
        max_new_tokens=500,
        do_sample=False,
        num_return_sequences=1,
        pad_token_id=tokenizer.tokenizer.pad_token_id,
        eos_token_id=tokenizer.tokenizer.eos_token_id,
    )

for key in dataset:
    my_keys = list(dataset[key].keys())
    for digit_key in my_keys:
        if int(digit_key) > 8:
            del dataset[key][digit_key]

data_collator = NumValueDataCollator(
        model_config_dict=config_dict, 
        tokenizer=tokenizer.tokenizer, 
        mlm=False, 
        return_tensors="pt", 
        response_template="=" # "<|bos|>"
    )

BATCH_SIZE = 16
for key in tqdm(dataset, desc="Processing tasks"):
    for digit_key in tqdm(dataset[key], desc=f"Processing {key}"):
        results = []
        for i in range(0, len(dataset[key][digit_key]), BATCH_SIZE):
            end_idx = min(i + BATCH_SIZE, len(dataset[key][digit_key]))

            texts = [f"<|bos|> {data['problem']} =" for data in dataset[key][digit_key][i:end_idx]]
            batched_inputs = [
                tokenizer(
                    t,
                    return_tensors="pt",
                )
                for t in texts
            ]
            for item in batched_inputs:
                del item['token_type_ids']
            batched_inputs = [
                {k: v.squeeze(0) for k, v in item.items()} for item in batched_inputs
            ]            
            
            inputs = data_collator(batched_inputs)

            del inputs['labels']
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
            
            result = tokenizer.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
            results += result
            
        for data, result in zip(dataset[key][digit_key], results):
            data['predicted_solution'] = result

json.dump(dataset, open(f"{PROJECT_FOLDER}/test_curriculum_{MODEL_NAME}.json", "w"), indent=4)
