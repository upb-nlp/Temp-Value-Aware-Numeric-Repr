import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from dotenv import load_dotenv
load_dotenv('../env_variables.txt')
import json
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer, AutoConfig, AutoModel
import wandb
import random
from num_value_model import NumValueModelForCausalLM, NumValueTokenizer
from custom_data_collators import NumValueDataCollator
from accelerate import Accelerator
from accelerate.utils import DataLoaderConfiguration
from transformers.loss.loss_utils import ForCausalLMLoss
from custom_learning_rate_scheduler import get_custom_one_cycle_then_flat_schedule_with_warmup
from calculate_dataset_metadata import calculate_total_rows

tokenizer = None


def tokenize_function(examples):
    global tokenizer
    global TOKENIZER_NAME
    global CONFIG_NAME
    global hf_token

    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME, token=hf_token, padding_side="left")

        config_dict = json.load(open(f"{CONFIG_NAME}/config.json", "r"))

        # Wrap in NumValueTokenizer
        tokenizer = NumValueTokenizer(tokenizer, model_config_dict=config_dict)

    text = f"<|bos|> {examples['problem']} = {examples['solution']}"

    inputs = tokenizer(
        text,
        return_tensors="pt",
    )
    inputs["no_tokens"] = inputs["input_ids"].shape[1] + 1
    inputs["attention_mask"] = inputs["attention_mask"].squeeze(0)
    inputs["input_ids"] = inputs["input_ids"].squeeze(0)
    for key in tokenizer.kept_features:
        inputs[key] = inputs[key].squeeze(0)

    # If the last token is not EOS, add it
    if inputs["input_ids"][-1] != tokenizer.tokenizer.eos_token_id:
        inputs["input_ids"] = torch.cat(
            (inputs["input_ids"], 
            torch.tensor([tokenizer.tokenizer.eos_token_id]))
        )
        inputs["attention_mask"] = torch.cat(
            (inputs["attention_mask"], torch.tensor([1]))
        )
        for key in tokenizer.kept_features:
            inputs[key] = torch.cat(
                (inputs[key], torch.zeros(1, inputs[key].shape[-1], dtype=torch.float))
            )

    return inputs

def filter_by_length(x):
    return x['no_tokens'] <= 2000

def prepare_dataset():
    train_dataset = load_dataset(f"{PROJECT_NAME}/curriculum_parquet_datasets/train_up_to_{DIGITS_SIZE}_parquet", streaming=True, split="train")

    val_datasets_raw = {
        k: load_dataset(path, streaming=True, split=split)
        for k, (path, split) in VAL_DATASETS.items()
    }

    # Tokenize
    train_dataset_tokenized = train_dataset.map(
        tokenize_function,
        remove_columns=["problem", "solution"],
    )
    val_datasets_tokenized = {
        k: ds.map(
            tokenize_function,
            remove_columns=["problem", "solution"],
        )
        for k, ds in val_datasets_raw.items()
    }


    train_dataset_tokenized = train_dataset_tokenized.filter(filter_by_length)
    val_datasets_tokenized = {
        k: ds.filter(filter_by_length) for k, ds in val_datasets_tokenized.items()
    }


    train_dataset_tokenized = train_dataset_tokenized.remove_columns("no_tokens")
    val_datasets_tokenized = {
        k: ds.remove_columns("no_tokens") for k, ds in val_datasets_tokenized.items()
    }

    train_dataset_tokenized = train_dataset_tokenized.remove_columns(["token_type_ids", 'ex', 'no_tokens'])

    val_datasets_tokenized = {
        k: ds.remove_columns(["token_type_ids", 'ex', 'no_tokens']) for k, ds in val_datasets_tokenized.items()
    }

    return train_dataset_tokenized, val_datasets_tokenized


def evaluate_single(model, val_dataloader, accelerator, max_num_steps, log_prefix):
    model.eval()
    loss = 0.0
    lm_loss_num_embedding = 0.0
    lm_loss_num_projection = 0.0
    reconstruction_loss = 0.0
    sum_lm_loss = 0.0
    num_processed_batches = 0

    for batch in tqdm(val_dataloader, total=max_num_steps, desc=f"Validation - {log_prefix}"):
        batch_size = batch["input_ids"].shape[0]
        num_processed_batches += 1

        with torch.no_grad():
            outputs = model(**batch)
            loss += outputs.loss.item()
            lm_loss_num_embedding += outputs.lm_loss_num_embedding.item()
            lm_loss_num_projection += outputs.lm_loss_num_projection.item()
            reconstruction_loss += outputs.reconstruction_loss.item()
            

            sum_lm_loss += ForCausalLMLoss(
                logits=outputs.logits, labels=batch["labels"], vocab_size=model.vocab_size, num_items_in_batch=batch_size, reduction="sum").item()

    # Convert to tensors & reduce
    to_reduce = {
        "loss": loss,
        "lm_loss_num_embedding": lm_loss_num_embedding,
        "lm_loss_num_projection": lm_loss_num_projection,
        "reconstruction_loss": reconstruction_loss,
        "sum_lm_loss": sum_lm_loss,
    }
    for k in list(to_reduce.keys()):
        to_reduce[k] = torch.tensor(to_reduce[k], device=accelerator.device)
        to_reduce[k] = accelerator.reduce(to_reduce[k], reduction="mean")

    if accelerator.is_main_process:
        denom = float(num_processed_batches) if num_processed_batches > 0 else 1.0
        loss = to_reduce["loss"].item() / denom
        reconstruction_loss = to_reduce["reconstruction_loss"].item() / denom
        lm_loss_num_embedding = to_reduce["lm_loss_num_embedding"].item() / denom
        lm_loss_num_projection = to_reduce["lm_loss_num_projection"].item() / denom
        sum_lm_loss = to_reduce["sum_lm_loss"].item() / denom

        wandb.log(
            {
                f"{log_prefix}/loss": loss,
                f"{log_prefix}/lm_loss_num_embedding": lm_loss_num_embedding,
                f"{log_prefix}/lm_loss_num_projection": lm_loss_num_projection,
                f"{log_prefix}/reconstruction_loss": reconstruction_loss,
                f"{log_prefix}/sum_lm_loss": sum_lm_loss,
                f"{log_prefix}/perplexity": torch.exp(torch.tensor(lm_loss_num_projection)).item(),
                f"important_val/{log_prefix}/sum_lm_loss": sum_lm_loss,
            }
        )

        # return a scalar useful for early stopping for this dataset
        return sum_lm_loss

def evaluate_all(model, val_dataloaders_dict, accelerator, max_steps_dict):
    results = {}
    for key, dl in val_dataloaders_dict.items():
        steps = max_steps_dict.get(key, None)
        results[key] = evaluate_single(
            model, dl, accelerator, steps, log_prefix=f"val/{key}"
        )
        accelerator.wait_for_everyone()
    # choose the primary key for early stopping
    return results.get(PRIMARY_VAL_KEY, None)
    

if __name__ == "__main__":
    random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic = True

    PROJECT_NAME = "Num-Value-Model"
    DIGITS_SIZE = 5
    WANDB_RUN_ID = ''

    BASE_MODEL_NAME = "openai-community/gpt2" #"meta-llama/Llama-3.2-1B" #"openai-community/gpt2"
    CHECKPOINT_MODEL_NAME = f"numbercookbook_up_to_{DIGITS_SIZE-2}_num_value_rnn"
    MODEL_SAVE_NAME = f"numbercookbook_up_to_{DIGITS_SIZE}_num_value_rnn"
    TOKENIZER_NAME = f"{PROJECT_NAME}/tokenizer_custom"
    CONFIG_NAME = f"{PROJECT_NAME}/config_custom_gpt2"
    HARDCODED_TRAIN_SIZE = {
        '3': calculate_total_rows(f"{PROJECT_NAME}/curriculum_parquet_datasets/train_up_to_3_parquet"),
        '5': calculate_total_rows(f"{PROJECT_NAME}/curriculum_parquet_datasets/train_up_to_5_parquet"),
        '7': calculate_total_rows(f"{PROJECT_NAME}/curriculum_parquet_datasets/train_up_to_7_parquet"),
        '9': calculate_total_rows(f"{PROJECT_NAME}/curriculum_parquet_datasets/train_up_to_9_parquet"),
        '10': calculate_total_rows(f"{PROJECT_NAME}/curriculum_parquet_datasets/train_up_to_10_parquet")
    }[str(DIGITS_SIZE)]

    LOAD_FROM_CHECKPOINT = False if DIGITS_SIZE == 3 else True
    NUM_EPOCHS = 1

    VAL_DATASETS = {
        "up_to_3": (f"{PROJECT_NAME}/curriculum_parquet_datasets/valid_up_to_3_parquet", "train"),
        "up_to_5": (f"{PROJECT_NAME}/curriculum_parquet_datasets/valid_up_to_5_parquet", "train"),
        "up_to_7": (f"{PROJECT_NAME}/curriculum_parquet_datasets/valid_up_to_7_parquet", "train"),
        #"up_to_9": (f"{PROJECT_NAME}/curriculum_parquet_datasets/valid_up_to_9_parquet", "train"),
        #"up_to_10": (f"{PROJECT_NAME}/curriculum_parquet_datasets/valid_up_to_10_parquet", "train"),
    }
    VAL_SIZES = {
        "up_to_3": calculate_total_rows(f"{PROJECT_NAME}/curriculum_parquet_datasets/valid_up_to_3_parquet"),
        "up_to_5": calculate_total_rows(f"{PROJECT_NAME}/curriculum_parquet_datasets/valid_up_to_5_parquet"),
        "up_to_7": calculate_total_rows(f"{PROJECT_NAME}/curriculum_parquet_datasets/valid_up_to_7_parquet"),
        #"up_to_9": calculate_total_rows(f"{PROJECT_NAME}/curriculum_parquet_datasets/valid_up_to_9_parquet"),
        #"up_to_10": calculate_total_rows(f"{PROJECT_NAME}/curriculum_parquet_datasets/valid_up_to_10_parquet"),
    }
    PRIMARY_VAL_KEY = f"up_to_{DIGITS_SIZE}"

    
    batch_size = 128
    gradient_accumulation_steps = 2
    
    config_dict = json.load(open(f"{CONFIG_NAME}/config.json", "r"))
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME, token=os.getenv("HF_TOKEN"), padding_side="left")
    tokenizer = NumValueTokenizer(tokenizer, model_config_dict=config_dict)

    config = AutoConfig.from_pretrained(CONFIG_NAME, token=os.getenv("HF_TOKEN"))
    base_model = AutoModel.from_config(AutoConfig.from_pretrained(CONFIG_NAME, token=os.getenv("HF_TOKEN")), attn_implementation="eager")
    model = NumValueModelForCausalLM(base_model, tokenizer.num_token_id)

    accelerator = Accelerator(
        gradient_accumulation_steps=gradient_accumulation_steps, 
        dataloader_config=DataLoaderConfiguration(dispatch_batches=True, split_batches=True)
    )

    # Only the main process logs in to Weights & Biases
    if accelerator.is_main_process:
        wandb.login(key=os.getenv("WANDB_TOKEN"))
        wandb.init(
            project="Num-Value-Model",
            entity="nlp-upb",
            group=f"{DIGITS_SIZE} digits",
            config={
                "info": "NumValue",
                "base_model": BASE_MODEL_NAME,
                "model_save_name": MODEL_SAVE_NAME,
                "tokenizer_name": TOKENIZER_NAME,
                "config_name": CONFIG_NAME,
                "learning_rate": "1e-3, 5e-5",
                **config_dict,
            },
            # id=WANDB_RUN_ID if LOAD_FROM_CHECKPOINT else None,
            # resume='allow' if LOAD_FROM_CHECKPOINT else None,
        )
        wandb_run_name = wandb.run.name
        print("WandB run name:", wandb_run_name)
    else:
        wandb_run_name = None


    accelerator.wait_for_everyone()

    model = accelerator.prepare(model)

    train_dataset_tokenized, val_datasets_tokenized = prepare_dataset()

    data_collator = NumValueDataCollator(
        model_config_dict=config_dict, 
        tokenizer=tokenizer.tokenizer, 
        mlm=False, 
        return_tensors="pt", 
        response_template="=" # "<|bos|>"
    )

    special_modules = [model.num_emb]
    special_ids = set()
    special_params = []
    for m in special_modules:
        for p in m.parameters():
            if p.requires_grad:
                special_ids.add(id(p))
                special_params.append(p)

    base_params = [p for p in model.parameters()
                   if p.requires_grad and id(p) not in special_ids]


    optimizer = torch.optim.AdamW([
        {
            "params": special_params,
            "lr": 1e-3,
        },
        {
            "params": base_params,
            "lr": 5e-5,
        }
    ])
    
    # optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
    scheduler = get_custom_one_cycle_then_flat_schedule_with_warmup(
        optimizer, 
        num_warmup_steps=HARDCODED_TRAIN_SIZE // batch_size // gradient_accumulation_steps // 30, 
        num_training_steps=HARDCODED_TRAIN_SIZE // batch_size // gradient_accumulation_steps, 
        num_cycles=1.0 / NUM_EPOCHS * 1,
    )

    
    # Dataloaders
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset_tokenized, 
        batch_size=batch_size, 
        collate_fn=data_collator, 
        drop_last=True,
        shuffle=False, 
        num_workers=16
    )
    val_dataloaders = {
        k: torch.utils.data.DataLoader(
            ds,
            batch_size=batch_size,
            collate_fn=data_collator,
            shuffle=False,
            drop_last=True,
            num_workers=1
        )
        for k, ds in val_datasets_tokenized.items()
    }

    # Prepare with accelerator
    prepared = accelerator.prepare(
        train_dataloader, *val_dataloaders.values(), optimizer, scheduler
    )
    train_dataloader = prepared[0]
    # re-map prepared val dataloaders back into a dict in the same key order
    prepared_vals = list(prepared[1:1+len(val_dataloaders)])
    val_dataloaders = {k: dl for (k, _), dl in zip(val_dataloaders.items(), prepared_vals)}
    optimizer = prepared[1+len(val_dataloaders)]
    scheduler = prepared[2+len(val_dataloaders)]

    # Steps per epoch (per val set)
    train_steps_per_epoch = HARDCODED_TRAIN_SIZE // batch_size
    val_steps_per_epoch = {
        k: (VAL_SIZES[k] // batch_size) for k in val_dataloaders.keys()
    }
    
    best_val_loss = float("inf")

    if LOAD_FROM_CHECKPOINT:
        accelerator.load_state(f"my_checkpoint_{CHECKPOINT_MODEL_NAME}")
        scheduler = get_custom_one_cycle_then_flat_schedule_with_warmup(
            optimizer, 
            num_warmup_steps=HARDCODED_TRAIN_SIZE // batch_size // gradient_accumulation_steps // 30, 
            num_training_steps=HARDCODED_TRAIN_SIZE // batch_size // gradient_accumulation_steps, 
            num_cycles=1.0 / NUM_EPOCHS * 1,
        )
        scheduler = accelerator.prepare(scheduler)

    for epoch in range(NUM_EPOCHS):
        optimizer.zero_grad()

        accelerator.wait_for_everyone()

        for step, batch in enumerate(tqdm(train_dataloader, total=train_steps_per_epoch, desc='Training')):            
            inferred_batch_size = batch["input_ids"].shape[0]
            model.train()
            with accelerator.accumulate(model):
                outputs = model(**batch, use_cache=False)
                loss_step = outputs.loss

                accelerator.backward(loss_step)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                
                with torch.no_grad():
                    # Compute additional losses
                    sum_lm_loss = ForCausalLMLoss(logits=outputs.logits, labels=batch["labels"], vocab_size=model.vocab_size, num_items_in_batch=inferred_batch_size, reduction="sum")
                    
                # Average the loss across all processes before logging
                reduced_loss = accelerator.gather(loss_step).mean().item()
                reduced_lm_loss_num_embedding = accelerator.gather(outputs.lm_loss_num_embedding).mean().item()
                reduced_lm_loss_num_projection = accelerator.gather(outputs.lm_loss_num_projection).mean().item()
                reduced_reconstruction_loss = accelerator.gather(outputs.reconstruction_loss).mean().item()
                reduced_sum_lm_loss = accelerator.gather(sum_lm_loss).mean().item()
                reduced_avg_norm_per_number = accelerator.gather(outputs.avg_norm_per_number).mean().item()
                reduced_avg_norm_per_word = accelerator.gather(outputs.avg_norm_per_word).mean().item()

                if accelerator.is_main_process:
                    wandb.log({
                        "train/loss": reduced_loss,
                        "train/lm_loss_num_embedding": reduced_lm_loss_num_embedding,
                        "train/lm_loss_num_projection": reduced_lm_loss_num_projection,
                        "train/reconstruction_loss": reduced_reconstruction_loss,
                        "train/sum_lm_loss": reduced_sum_lm_loss,
                        "train/perplexity": torch.exp(torch.tensor(reduced_lm_loss_num_projection)).item(),
                        "train/grad_norm": grad_norm,
                        "train/learning_rate": scheduler.get_last_lr(),
                        "train/avg_norm_per_number": reduced_avg_norm_per_number,
                        "train/avg_norm_per_word": reduced_avg_norm_per_word,
                    })

                # Evaluate at certain intervals
                if (step + 1) % int(0.2 * train_steps_per_epoch) == 0 and step > 0:
                    curr_val_loss = evaluate_all(model, val_dataloaders, accelerator, val_steps_per_epoch)
                    accelerator.wait_for_everyone()
                    if not curr_val_loss:
                        ok_to_save = torch.tensor(0, device=accelerator.device)
                    elif curr_val_loss < best_val_loss:
                        best_val_loss = curr_val_loss
                        ok_to_save = torch.tensor(1, device=accelerator.device)
                    else:
                        ok_to_save = torch.tensor(0, device=accelerator.device)
                    accelerator.wait_for_everyone()
                    gathered_ok_to_save = accelerator.gather(ok_to_save).max().item()
                    if gathered_ok_to_save == 1:
                        accelerator.save_model(model=model, save_directory=f"best_model_{MODEL_SAVE_NAME}", safe_serialization=True)

                    accelerator.wait_for_everyone()
                    accelerator.save_state(output_dir=f"my_checkpoint_{MODEL_SAVE_NAME}")
                    accelerator.wait_for_everyone()

        # End of epoch eval
        with torch.no_grad():
            curr_val_loss = evaluate_all(model, val_dataloaders, accelerator, val_steps_per_epoch)
            accelerator.wait_for_everyone()
            if not curr_val_loss:
                ok_to_save = torch.tensor(0, device=accelerator.device)
            elif curr_val_loss < best_val_loss:
                best_val_loss = curr_val_loss
                ok_to_save = torch.tensor(1, device=accelerator.device)
            else:
                ok_to_save = torch.tensor(0, device=accelerator.device)
            accelerator.wait_for_everyone()
            gathered_ok_to_save = accelerator.gather(ok_to_save).max().item()
            if gathered_ok_to_save == 1:
                accelerator.save_model(model=model, save_directory=f"best_model_{MODEL_SAVE_NAME}", safe_serialization=True)

            accelerator.wait_for_everyone()
            accelerator.save_state(output_dir=f"my_checkpoint_{MODEL_SAVE_NAME}")
            accelerator.wait_for_everyone()
        print("Model saved")
    