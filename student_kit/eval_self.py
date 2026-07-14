from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from student_kit.common import extract_svg, format_prompt, load_chat_jsonl
from student_kit.reward import score_svg


def load_model(model_dir: str, adapter_dir: str | None):
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir or model_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype)
    if adapter_dir:
        model = PeftModel.from_pretrained(model, adapter_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    return tokenizer, model, device


@torch.no_grad()
def generate_one(tokenizer, model, device: str, system: str, user: str, max_new_tokens: int) -> str:
    prompt = format_prompt(system, user)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    output = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    generated = output[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def evaluate_model(name: str, model_dir: str, adapter_dir: str | None, records, max_new_tokens: int):
    tokenizer, model, device = load_model(model_dir, adapter_dir)
    examples = []
    totals = []
    component_totals: dict[str, float] = {}
    for index, row in enumerate(tqdm(records, desc=name), 1):
        raw = generate_one(tokenizer, model, device, row["system"], row["user"], max_new_tokens)
        svg = extract_svg(raw)
        breakdown = score_svg(row["user"], svg, return_breakdown=True)
        totals.append(float(breakdown["total"]))
        for key, value in breakdown.items():
            if key != "total":
                component_totals[key] = component_totals.get(key, 0.0) + float(value)
        examples.append(
            {
                "index": index,
                "prompt": row["user"],
                "prediction": svg,
                "target": row["assistant"],
                "reward": breakdown,
            }
        )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    n = max(1, len(totals))
    return {
        "name": name,
        "mean_reward": round(sum(totals) / n, 4),
        "min_reward": round(min(totals), 4) if totals else None,
        "max_reward": round(max(totals), 4) if totals else None,
        "n": len(totals),
        "component_means": {k: round(v / n, 4) for k, v in sorted(component_totals.items())},
        "examples": examples,
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("valid_file", nargs="?", default="logo-detailed-prompt/valid.jsonl")
    parser.add_argument("--model", default="gemma3-270m")
    parser.add_argument("--adapter", default="adapter")
    parser.add_argument("--output", default="results.json")
    parser.add_argument("--max-new-tokens", type=int, default=900)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = load_chat_jsonl(args.valid_file)
    adapter_path = Path(args.adapter)
    has_adapter = (adapter_path / "adapter_model.safetensors").exists()

    base = evaluate_model("base", args.model, None, records, args.max_new_tokens)
    tuned = None
    if has_adapter:
        tuned = evaluate_model("fine_tuned", args.model, args.adapter, records, args.max_new_tokens)

    result = {
        "status": "complete" if tuned else "base_only",
        "valid_set": args.valid_file,
        "generation": {
            "max_new_tokens": args.max_new_tokens,
            "do_sample": False,
        },
        "base_model": {
            "name": "Gemma 3 270M",
            "modelscope_id": "google/gemma-3-270m",
            "local_dir": args.model,
            "mean_reward": base["mean_reward"],
            "n": base["n"],
            "min_reward": base["min_reward"],
            "max_reward": base["max_reward"],
            "component_means": base["component_means"],
        },
        "fine_tuned_model": None,
        "delta": None,
        "examples": {
            "base": base["examples"],
        },
    }
    if tuned:
        result["fine_tuned_model"] = {
            "adapter": args.adapter,
            "mean_reward": tuned["mean_reward"],
            "n": tuned["n"],
            "min_reward": tuned["min_reward"],
            "max_reward": tuned["max_reward"],
            "component_means": tuned["component_means"],
        }
        result["delta"] = round(tuned["mean_reward"] - base["mean_reward"], 4)
        result["examples"]["fine_tuned"] = tuned["examples"]

    Path(args.output).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ["status", "base_model", "fine_tuned_model", "delta"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
