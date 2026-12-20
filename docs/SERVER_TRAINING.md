# Server training guide

The recommended workflow is to develop and inspect the code on a workstation, then install the project and run training on a Linux server with persistent storage. The workstation does not need CUDA or the training corpus.

## 1. Server environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

The project CI matrix currently covers Python 3.10–3.12. Newer Python versions are not covered by CI and require compatible PyTorch and dependency wheels. Install PyTorch 2.3 or newer using the official selector, matching the server OS, Python version and compatible NVIDIA driver/CUDA combination:

<https://pytorch.org/get-started/locally/>

Do not copy a CUDA install command from a different server. Verify:

```bash
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU count:', torch.cuda.device_count())"
nvidia-smi
```

Install the project:

```bash
python -m pip install -e ".[dev]"
```

For local Hugging Face Transformers adapter validation, use `python -m pip install -e ".[dev,hub]"`.

PyTorch is intentionally absent from automatic dependency resolution; the server operator installs the compatible PyTorch build first.

## 2. Health check and tests

```bash
python scripts/doctor.py
oryu-smoke-test
pytest -q
```

The smoke test validates model initialization, forward loss, backward gradients and short generation. Passing tests validates software paths only; it is not a measure of language or reasoning capability.

## 3. Data protocol

The initial adapter accepts UTF-8 `.txt` files and treats blank-line-separated paragraphs as documents. Before use, maintain a completed copy of `configs/dataset_manifest.template.yaml`. Record source, acquisition date/version, license/permission basis, allowed uses, processing steps, splits, privacy/legal review and limitations.

Audit the manifest and raw text:

```bash
oryu-data-audit --input /data/oryu/raw_text \
  --manifest /data/oryu/dataset-manifest.yaml \
  --output /data/oryu/dataset-audit.json
```

This audit verifies required manifest fields, hashes source files and counts exact duplicate paragraphs. It does not determine whether rights exist, detect all sensitive data, remove near-duplicates, identify harmful text or check benchmark contamination. Conduct appropriate human and automated review before training.

Prepare the token streams:

```bash
oryu-prepare --input /data/oryu/raw_text \
  --output-dir /data/oryu/tokenized --vocab-size 16000 \
  --validation-fraction 0.02 --test-fraction 0.02 --seed 1337
```

Outputs: `tokenizer.json`, `train.bin`, `validation.bin`, `test.bin` and `dataset_info.txt`. Tokenizer training uses only the training split. Preserve the tokenizer with every checkpoint.

## 4. Estimate hardware before choosing model size

```bash
oryu-model-info --config configs/oryu-1b-template.yaml
```

This reports parameter count and weight/optimizer memory floors. These are not GPU-memory requirements: activations, attention, CUDA workspaces, allocator fragmentation and runtime overhead add substantial memory. Benchmark small experiments on the actual hardware before committing a large run.

## 5. Single-GPU pretraining

`configs/server-32m-bf16.yaml` is a small experiment starting point, not a universal fit guarantee:

```bash
oryu-train --config configs/server-32m-bf16.yaml \
  --data-dir /data/oryu/tokenized \
  --output-dir /data/oryu/checkpoints
```

Precision options:

- `bf16`: CUDA BF16; requires hardware that reports BF16 support.
- `fp16`: CUDA FP16 with gradient scaling; watch for instability.
- `"no"`: full precision, more memory and generally slower on accelerators.

## 6. Single-node multi-GPU DDP pretraining

Oryu pretraining supports single-node PyTorch DistributedDataParallel. Use one process per GPU:

```bash
torchrun --standalone --nproc_per_node=4 -m oryu.train \
  --config configs/server-32m-bf16.yaml \
  --data-dir /data/oryu/tokenized \
  --output-dir /data/oryu/checkpoints
```

Replace `4` with the number of local GPUs. `batch_size` is per process; global batch size is `batch_size * grad_accum_steps * world_size`. Every rank must see the same data and output paths. This implementation is not multi-node training and does not provide FSDP/tensor/pipeline parallelism. SFT and GRPO are still single-device.

For DDP resume, use the same number of processes as the original run so each rank's RNG state maps to the same rank. Do not change the world size and assume bitwise-equivalent continuation.

## 7. Resume and interruption handling

`latest/` stores SafeTensors weights plus optimizer, scaler and RNG state. The training loop handles Ctrl+C and SIGTERM by attempting to save a final resumable checkpoint. The process manager should deliver termination to all local rank processes; keep the process group and shared filesystem available during shutdown.

Resume:

```bash
oryu-train --config configs/server-32m-bf16.yaml \
  --data-dir /data/oryu/tokenized \
  --output-dir /data/oryu/checkpoints \
  --resume /data/oryu/checkpoints/run-.../latest
```

Increase `training.max_steps` to continue beyond the prior step count. The cosine schedule uses the current config, so a changed max-step target changes the remaining schedule; record that as an experiment change. `best/` and `final/` are inference checkpoints, not optimizer-resume checkpoints.

Keep run output, datasets and manifests on persistent storage. `training_state.pt` is loaded with `weights_only=True` and must only be loaded from trusted Oryu checkpoints. Exact bitwise reproducibility across GPUs, drivers, PyTorch versions and kernels is not guaranteed.

## 8. SFT and GRPO

SFT consumes independent JSONL files (`prompt`, `response`) and currently loads encoded examples into host memory. It is single-device and has checkpoint resume:

```bash
oryu-sft-train --checkpoint /data/oryu/checkpoints/run-.../best \
  --tokenizer /data/oryu/tokenized/tokenizer.json \
  --train-jsonl /data/oryu/sft/train.jsonl \
  --validation-jsonl /data/oryu/sft/validation.jsonl \
  --output-dir /data/oryu/sft-run --steps 5000
```

GRPO consumes independent prompt/answer JSONL files and uses exact-answer rewards for tasks with objectively checkable answers. It is a single-device baseline, not a general reward-model or large-scale RLHF stack:

```bash
oryu-grpo-train --checkpoint /data/oryu/sft-run/best \
  --tokenizer /data/oryu/tokenized/tokenizer.json \
  --train-jsonl /data/oryu/grpo/train.jsonl \
  --validation-jsonl /data/oryu/grpo/validation.jsonl \
  --output-dir /data/oryu/grpo-run --steps 500
```

For both stages, keep the training and validation files separate. Use a third held-out test set for final evaluation. Do not use the held-out test set for tuning.

## 9. Evaluation and export

Evaluate held-out language-model perplexity:

```bash
oryu-evaluate-lm --checkpoint /data/oryu/checkpoints/run-.../best \
  --data-dir /data/oryu/tokenized \
  --output /data/oryu/evaluations/perplexity.json
```

Evaluate exact-answer reasoning tasks:

```bash
oryu-evaluate --checkpoint /data/oryu/grpo-run/best \
  --tokenizer /data/oryu/tokenized/tokenizer.json \
  --dataset-jsonl /data/oryu/grpo/test.jsonl \
  --output /data/oryu/evaluations/reasoning-test.json
```

Export a Hugging Face upload directory:

```bash
oryu-export-hf --checkpoint /data/oryu/grpo-run/best \
  --tokenizer /data/oryu/tokenized/tokenizer.json \
  --output-dir /data/oryu/hub-export/Oryu-1B \
  --model-id your-org/Oryu-1B
```

The export uses a custom Transformers adapter requiring `trust_remote_code=True`. There is no KV cache and padded batches are rejected. Install the optional `hub` dependencies and test the exported directory before publishing. Review all custom code before allowing it to execute. The generated model card is a template and must be completed with verified data, compute, results, limitations and weight/tokenizer licensing.


## 10. Upload to Hugging Face

After you have reviewed the exported files and completed the model card, install the optional Hub package and use a token with write access. Keep the token out of the repository and command-line arguments:

```bash
python -m pip install -e ".[hub]"
read -rsp "Hugging Face token: " HF_TOKEN; echo; export HF_TOKEN
oryu-push-hf --folder /data/oryu/hub-export/Oryu-1B \
  --model-id your-org/Oryu-1B --create-repo --private
```

Omit `--private` for a public repository. Omit `--create-repo` when the destination already exists. Inspect the repository's contents and access settings after upload.
