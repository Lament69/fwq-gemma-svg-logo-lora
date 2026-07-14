# Environment Setup

This workspace is configured for the Part B Gemma 3 270M LoRA assignment.

## Virtual Environment

The Python environment is local to the project:

```powershell
.\.venv\Scripts\Activate.ps1
```

Core packages installed:

- `torch==2.12.1+cu126`
- `transformers==5.12.1`
- `peft==0.19.1`
- `accelerate==1.14.0`
- `datasets==4.8.4`
- `modelscope==1.38.0`
- `ms-swift==4.3.2`

Verified GPU:

- NVIDIA GeForce RTX 4070 SUPER
- CUDA available through PyTorch CUDA 12.6 wheel

## Base Model

The base model has been downloaded from ModelScope:

```text
google/gemma-3-270m -> ./gemma3-270m
```

The local model directory contains `model.safetensors`, tokenizer files, and config files.

ModelScope was run with a workspace-local cache because the default user cache was not writable:

```powershell
.\.venv\Scripts\modelscope.exe download google/gemma-3-270m --cache-dir .\.modelscope-cache --local-dir .\gemma3-270m --force
```

## Verification

Run:

```powershell
.\.venv\Scripts\python.exe verify_env.py
```

Expected result: package versions, `cuda_available=True`, and a tiny generation from `./gemma3-270m`.
