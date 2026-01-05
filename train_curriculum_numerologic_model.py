import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from dotenv import load_dotenv
load_dotenv(dotenv_path="../env_variables.txt")
import json
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer, AutoConfig, AutoModelForCausalLM
import wandb
import random
from custom_data_collators import DataCollatorForCompletionOnlyLM
from accelerate import Accelerator
from accelerate.utils import DataLoaderConfiguration
from transformers.loss.loss_utils import ForCausalLMLoss
from custom_learning_rate_scheduler import get_custom_one_cycle_then_flat_schedule_with_warmup
from calculate_dataset_metadata import calculate_total_rows
from numerologic_tokenizer_utils import redo_string_numerologic

def tokenize_function(examples, tokenizer):
    text = f"<|bos|> {examples['problem']} = {examples['solution']}"
    text = redo_string_numerologic(text)

    inputs = tokenizer(
        text,
        return_tensors="pt",
    )
    inputs["no_tokens"] = inputs["input_ids"].shape[1] + 1
    inputs["attention_mask"] = inputs["attention_mask"].squeeze(0)
    inputs["input_ids"] = inputs["input_ids"].squeeze(0)

    # If the last token is not EOS, add it
    if inputs["input_ids"][-1] != tokenizer.eos_token_id:
        inputs["input_ids"] = torch.cat(
            (inputs["input_ids"], 
            torch.tensor([tokenizer.eos_token_id]))
        )
        inputs["attention_mask"] = torch.cat(
            (inputs["attention_mask"], torch.tensor([1]))
        )
    return inputs

def filter_by_length(x):
    return x['no_tokens'] <= 2000

def prepare_dataset(tokenizer):
    train_dataset = load_dataset(f"{PROJECT_NAME}/curriculum_parquet_datasets/train_up_to_{DIGITS_SIZE}_parquet", streaming=True, split="train")

    val_datasets_raw = {
        k: load_dataset(path, streaming=True, split=split)
        for k, (path, split) in VAL_DATASETS.items()
    }

    # Tokenize
    train_dataset_tokenized = train_dataset.map(
        tokenize_function,
        remove_columns=["problem", "solution"],
        fn_kwargs={"tokenizer": tokenizer},
    )
    val_datasets_tokenized = {
        k: ds.map(
            tokenize_function,
            remove_columns=["problem", "solution"],
            fn_kwargs={"tokenizer": tokenizer},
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
    sum_lm_loss = 0.0
    num_processed_batches = 0

    for batch in tqdm(val_dataloader, total=max_num_steps, desc=f"Validation - {log_prefix}"):
        batch_size = batch["input_ids"].shape[0]
        num_processed_batches += 1

        with torch.no_grad():
            outputs = model(**batch)
            loss += outputs.loss.item()
            sum_lm_loss += ForCausalLMLoss(logits=outputs.logits, labels=batch["labels"], vocab_size=model.config.vocab_size, num_items_in_batch=batch_size, reduction="sum").item()
            
    # Convert to tensors & reduce
    to_reduce = {
        "loss": loss,
        "sum_lm_loss": sum_lm_loss,
    }
    for k in list(to_reduce.keys()):
        to_reduce[k] = torch.tensor(to_reduce[k], device=accelerator.device)
        to_reduce[k] = accelerator.reduce(to_reduce[k], reduction="mean")

    if accelerator.is_main_process:
        denom = float(num_processed_batches) if num_processed_batches > 0 else 1.0
        loss = to_reduce["loss"].item() / denom
        sum_lm_loss = to_reduce["sum_lm_loss"].item() / denom

        wandb.log(
            {
                f"{log_prefix}/loss": loss,
                f"{log_prefix}/sum_lm_loss": sum_lm_loss,
                f"{log_prefix}/perplexity": torch.exp(torch.tensor(loss)).item(),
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
    DIGITS_SIZE = 7
    WANDB_RUN_ID = ''

    BASE_MODEL_NAME = "openai-community/gpt2" #"openai-community/gpt2"
    CHECKPOINT_MODEL_NAME = f"numbercookbook_up_to_{DIGITS_SIZE-2}_numerologicc"
    MODEL_SAVE_NAME = f"numbercookbook_up_to_{DIGITS_SIZE}_numerologicc"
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
    tokenizer.add_tokens(["<sn>", "<mn>", "<en>"])
    model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(CONFIG_NAME, token=os.getenv("HF_TOKEN")))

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
            config={
                "info": "Numerologic",
                "base_model": BASE_MODEL_NAME,
                "model_save_name": MODEL_SAVE_NAME,
                "tokenizer_name": TOKENIZER_NAME,
                "config_name": CONFIG_NAME,
                **config_dict,
            },
            #id=WANDB_RUN_ID if LOAD_FROM_CHECKPOINT else None,
            #resume='allow' if LOAD_FROM_CHECKPOINT else None,
        )
        wandb_run_name = wandb.run.name
        print("WandB run name:", wandb_run_name)
    else:
        wandb_run_name = None


    accelerator.wait_for_everyone()

    model = accelerator.prepare(model)

    train_dataset_tokenized, val_datasets_tokenized = prepare_dataset(tokenizer)

    data_collator = DataCollatorForCompletionOnlyLM(
        tokenizer=tokenizer, 
        mlm=False, 
        return_tensors="pt", 
        response_template="="
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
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
                outputs = model(**batch)
                loss_step = outputs.loss

                accelerator.backward(loss_step)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                
                with torch.no_grad():
                    # Compute additional losses
                    sum_lm_loss = ForCausalLMLoss(logits=outputs.logits, labels=batch["labels"], vocab_size=model.config.vocab_size, num_items_in_batch=inferred_batch_size, reduction="sum")
                    
                # Average the loss across all processes before logging
                reduced_loss = accelerator.gather(loss_step).mean().item()
                reduced_sum_lm_loss = accelerator.gather(sum_lm_loss).mean().item()

                if accelerator.is_main_process:
                    wandb.log({
                        "train/loss": reduced_loss,
                        "train/sum_lm_loss": reduced_sum_lm_loss,
                        "train/perplexity": torch.exp(torch.tensor(reduced_loss)).item(),
                        "train/grad_norm": grad_norm,
                        "train/learning_rate": scheduler.get_last_lr(),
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
    