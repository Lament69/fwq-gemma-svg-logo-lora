from __future__ import annotations

import json
from pathlib import Path

import torch
import transformers
import peft
import datasets
import modelscope
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_DIR = Path("gemma3-270m")


def main() -> None:
    info = {
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "device_count": torch.cuda.device_count(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "datasets": datasets.__version__,
        "modelscope": modelscope.__version__,
        "model_dir_exists": MODEL_DIR.exists(),
        "model_safetensors_exists": (MODEL_DIR / "model.safetensors").exists(),
    }
    print(json.dumps(info, indent=2))

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available to PyTorch.")
    if not (MODEL_DIR / "model.safetensors").exists():
        raise SystemExit("Base model is missing: gemma3-270m/model.safetensors")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16).to("cuda")
    inputs = tokenizer("Output a tiny SVG logo:", return_tensors="pt").to("cuda")
    output = model.generate(**inputs, max_new_tokens=16, do_sample=False)
    print(tokenizer.decode(output[0], skip_special_tokens=True))
    print("verification_ok")


if __name__ == "__main__":
    main()
