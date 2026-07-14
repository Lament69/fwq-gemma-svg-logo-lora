from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from pathlib import Path

import torch
import yaml
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from student_kit.common import format_prompt, load_chat_jsonl


class LogoSvgDataset(Dataset):
    def __init__(self, records, tokenizer, max_length: int):
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        row = self.records[index]
        prompt = format_prompt(row["system"], row["user"])
        target = row["assistant"] + self.tokenizer.eos_token
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False).input_ids
        target_ids = self.tokenizer(target, add_special_tokens=False).input_ids

        available_target = max(1, self.max_length - len(prompt_ids))
        if len(target_ids) > available_target:
            target_ids = target_ids[:available_target]
        input_ids = prompt_ids + target_ids
        labels = [-100] * len(prompt_ids) + target_ids

        if len(input_ids) > self.max_length:
            input_ids = input_ids[-self.max_length :]
            labels = labels[-self.max_length :]

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def collate_batch(batch, pad_token_id: int):
    max_len = max(len(item["input_ids"]) for item in batch)
    input_ids = []
    labels = []
    attention_mask = []
    for item in batch:
        pad_len = max_len - len(item["input_ids"])
        input_ids.append(torch.cat([item["input_ids"], torch.full((pad_len,), pad_token_id)]))
        labels.append(torch.cat([item["labels"], torch.full((pad_len,), -100)]))
        attention_mask.append(torch.cat([torch.ones(len(item["input_ids"])), torch.zeros(pad_len)]))
    return {
        "input_ids": torch.stack(input_ids),
        "labels": torch.stack(labels),
        "attention_mask": torch.stack(attention_mask).long(),
    }


@torch.no_grad()
def evaluate_loss(model, loader, device: str) -> float:
    model.eval()
    losses: list[float] = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        loss = model(**batch).loss
        losses.append(float(loss.detach().cpu()))
    model.train()
    return sum(losses) / max(1, len(losses))


def load_config(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="train_config.yaml")
    parser.add_argument("--model", default=None)
    parser.add_argument("--train-file", default=None)
    parser.add_argument("--valid-file", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--rank", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--train-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--eval-steps", type=int, default=None)
    parser.add_argument("--early-stopping-patience", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(Path(args.config))
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    model_path = args.model or cfg["model"]
    train_file = args.train_file or cfg["dataset"][0]
    valid_file = args.valid_file or cfg["val_dataset"][0]
    output_dir = Path(args.output_dir or cfg.get("output_dir", "adapter"))
    run_dir = Path(args.run_dir or cfg.get("run_dir", "runs/peft-logo-lora"))
    run_dir.mkdir(parents=True, exist_ok=True)

    rank = args.rank or int(cfg.get("lora_rank", 16))
    alpha = int(cfg.get("lora_alpha", rank * 2))
    dropout = float(cfg.get("lora_dropout", 0.05))
    learning_rate = args.learning_rate or float(cfg.get("learning_rate", 2e-4))
    epochs = args.epochs or int(cfg.get("num_train_epochs", 3))
    max_length = args.max_length or int(cfg.get("max_length", 1536))
    batch_size = args.batch_size or int(cfg.get("per_device_train_batch_size", 2))
    grad_accum = args.grad_accum or int(cfg.get("gradient_accumulation_steps", 4))
    eval_steps = args.eval_steps or int(cfg.get("eval_steps", 10))
    early_stopping_patience = (
        args.early_stopping_patience
        if args.early_stopping_patience is not None
        else int(cfg.get("early_stopping_patience", 3))
    )
    target_modules = cfg.get(
        "target_modules",
        ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_records = load_chat_jsonl(train_file)
    valid_records = load_chat_jsonl(valid_file)
    if args.train_samples:
        train_records = train_records[: args.train_samples]

    train_set = LogoSvgDataset(train_records, tokenizer, max_length)
    valid_set = LogoSvgDataset(valid_records, tokenizer, max_length)
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_batch(b, tokenizer.pad_token_id),
    )
    valid_loader = DataLoader(
        valid_set,
        batch_size=max(1, min(batch_size, 4)),
        shuffle=False,
        collate_fn=lambda b: collate_batch(b, tokenizer.pad_token_id),
    )

    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype)
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    lora_config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=target_modules,
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config).to(device)
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=float(cfg.get("weight_decay", 0.01)))
    update_steps = math.ceil(len(train_loader) * epochs / grad_accum)
    warmup_steps = max(1, int(update_steps * float(cfg.get("warmup_ratio", 0.05))))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, update_steps)

    best_eval = float("inf")
    history = []
    global_step = 0
    evaluations_without_improvement = 0
    stopped_early = False
    model.train()

    for epoch in range(1, epochs + 1):
        progress = tqdm(train_loader, desc=f"epoch {epoch}/{epochs}")
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(progress, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss / grad_accum
            loss.backward()
            if step % grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                progress.set_postfix(loss=f"{float(loss.detach().cpu()) * grad_accum:.4f}")

                if global_step % eval_steps == 0 or global_step == update_steps:
                    eval_loss = evaluate_loss(model, valid_loader, device)
                    event = {"step": global_step, "epoch": epoch, "eval_loss": eval_loss}
                    history.append(event)
                    print(json.dumps(event, ensure_ascii=False))
                    if eval_loss < best_eval:
                        best_eval = eval_loss
                        evaluations_without_improvement = 0
                        output_dir.mkdir(parents=True, exist_ok=True)
                        model.save_pretrained(output_dir)
                        tokenizer.save_pretrained(output_dir)
                    else:
                        evaluations_without_improvement += 1
                        if evaluations_without_improvement >= early_stopping_patience:
                            stopped_early = True
                            print(f"early_stopping step={global_step} best_eval_loss={best_eval:.6f}")
                            break
        if stopped_early:
            break

    if not (output_dir / "adapter_model.safetensors").exists():
        output_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)

    metadata = {
        "model": model_path,
        "train_file": str(train_file),
        "valid_file": str(valid_file),
        "train_rows": len(train_records),
        "valid_rows": len(valid_records),
        "rank": rank,
        "lora_alpha": alpha,
        "lora_dropout": dropout,
        "learning_rate": learning_rate,
        "epochs": epochs,
        "max_length": max_length,
        "batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "best_eval_loss": best_eval,
        "early_stopping_patience": early_stopping_patience,
        "stopped_early": stopped_early,
        "history": history,
        "mask_prompt": True,
    }
    (run_dir / "train_history.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    shutil.copyfile(run_dir / "train_history.json", output_dir / "train_history.json")
    print("saved_adapter", str(output_dir))


if __name__ == "__main__":
    main()
