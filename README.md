# Oryu Training Framework

**Repository:** `oryu-training-framework`  
**Model family:** Oryu  
**Release:** `v1.0.1`  
**Purpose:** an open-source PyTorch codebase for training Oryu-family decoder-only language models from random initialization and running basic reasoning-oriented post-training experiments.

> **Important:** This release is a training framework, not a trained model. It contains no pretrained weights and no training corpus. It does not establish that an Oryu checkpoint can reason reliably. Model capability must be measured after training on documented, legally usable data and evaluated on held-out tasks.

## Naming

Keep the framework and model naming distinct:

- Repository/package: `oryu-training-framework`
- Python package and CLI namespace: `oryu` / `oryu-*`
- Model family: **Oryu**
- Future model releases: `Oryu-125M`, `Oryu-1B`, `Oryu-3B`, etc. Use a size label only after verifying the actual parameter count of the released checkpoint.

`configs/oryu-1b-template.yaml` describes a roughly 1.058B-parameter architecture. It is a configuration template, not a claim that an Oryu-1B model has been trained.

## What v1.0.1 includes

- Native decoder-only Transformer with RoPE, RMSNorm, grouped-query attention (GQA), PyTorch SDPA, SwiGLU and tied input/output embeddings.
- Byte-level BPE tokenizer training and a basic UTF-8 text-corpus preparation pipeline.
- Document-level train/validation/test splitting and exact-document deduplication.
- From-scratch next-token pretraining with AdamW, gradient accumulation, gradient clipping, warmup, cosine decay, validation and CSV metrics.
- Single-process training and **single-node PyTorch DistributedDataParallel (DDP) pretraining through `torchrun`**.
- Periodic SafeTensors model checkpoints and resumable training state (optimizer, scaler and per-rank RNG state).
- Graceful checkpoint attempts on Ctrl+C and SIGTERM.
- Single-process supervised fine-tuning (SFT) with prompt-loss masking and resumable optimizer checkpoints.
- Single-device answer-verifiable GRPO baseline with rollout sampling, group-relative advantages, clipped policy updates and optional reference-policy KL regularization.
- Dataset provenance manifest validation and corpus file/duplicate auditing.
- Held-out language-model perplexity evaluation and JSONL exact-answer evaluation.
- Hugging Face Transformers custom-code export adapter, model-card template and file-hash manifest.
- Model-size/memory estimator, environment diagnostics, automated tests and GitHub Actions workflow.

## What it does not include

This is a focused research framework, not a production foundation-model platform. In particular:

- No pretrained weights, datasets, tokenizer artifacts from a real corpus, or benchmark results are included.
- No multi-node training, FSDP, tensor parallelism or pipeline parallelism.
- DDP is implemented for **pretraining only**. SFT and GRPO are single-process/single-device baselines.
- SFT currently loads its JSONL examples into memory and does not provide packed-sequence training or distributed SFT.
- GRPO is limited to tasks with deterministic exact-answer rewards. It is not a general reward model, open-ended preference judge, or full RLHF stack.
- Data tooling does not automatically establish legal rights, remove PII, detect near-duplicates, identify low-quality/harmful text, or detect benchmark contamination. Human review and suitable external tools are required.
- The Hugging Face adapter uses custom model code (`trust_remote_code=True`), has no KV cache and currently supports unpadded input batches only.
- No capability claim can be made until a model has been trained and evaluated. A small model or insufficient token budget will have limited capability regardless of the training code.

## Requirements

- Python 3.10–3.12 are covered by the project CI matrix. Newer Python versions may work when compatible PyTorch and dependency wheels are available, but are not currently covered by CI.
- PyTorch 2.3 or newer, installed separately for the target host.
- Linux is recommended for server training; Windows and macOS may work for development but are not the main training target.
- A compatible NVIDIA driver/CUDA-enabled PyTorch build for CUDA training. BF16 requires a GPU that reports BF16 support.

PyTorch is intentionally **not** an automatic project dependency. Install the build appropriate for the machine first; a generic pip install must not guess whether the host needs CPU, CUDA or another accelerator build.

## Installation

Create an environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install PyTorch using the official selector, matching the server's operating system, Python version and CUDA/driver combination:

<https://pytorch.org/get-started/locally/>

Verify that the selected build sees the hardware:

```bash
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPUs:', torch.cuda.device_count())"
nvidia-smi
```

Install Oryu and development/test dependencies:

```bash
python -m pip install -e ".[dev]"
```

For local Hugging Face Transformers adapter loading tests and export validation, install the optional Hub dependencies too:

```bash
python -m pip install -e ".[dev,hub]"
```

The `hub` extra includes `protobuf`, which Transformers may require when loading the exported tokenizer through `AutoTokenizer`.

Run environment diagnostics and tests:

```bash
python scripts/doctor.py
oryu-smoke-test
pytest -q
```

The smoke test and automated tests validate code paths. They do not train a useful language model or prove reasoning ability.

## Prepare a corpus

Curate a corpus of UTF-8 `.txt` files. The initial adapter treats blank-line-separated paragraphs as documents. Complete a copy of `configs/dataset_manifest.template.yaml` for every dataset release and document each source, license/permission basis, allowed uses, processing, splits and review status.

Run the provenance/duplicate audit:

```bash
oryu-data-audit \
  --input /data/oryu/raw_text \
  --manifest /data/oryu/dataset-manifest.yaml \
  --output /data/oryu/dataset-audit.json
```

A successful audit checks manifest completeness, source file hashes and exact duplicate paragraphs only. It is **not** legal approval, PII screening, near-duplicate removal or a quality/safety review.

Prepare token streams and tokenizer:

```bash
oryu-prepare \
  --input /data/oryu/raw_text \
  --output-dir /data/oryu/tokenized \
  --vocab-size 16000 \
  --validation-fraction 0.02 \
  --test-fraction 0.02 \
  --seed 1337
```

Outputs include `tokenizer.json`, `train.bin`, `validation.bin`, `test.bin` and `dataset_info.txt`. The tokenizer is trained on the training split only. Keep the exact tokenizer with all checkpoints derived from it. Never replace the tokenizer during SFT or evaluation.

## Estimate a model configuration

Before reserving a server, estimate parameter count and minimum optimizer/weight memory:

```bash
oryu-model-info --config configs/oryu-1b-template.yaml
```

The estimate excludes activations, attention workspaces, temporary buffers, allocator fragmentation, checkpoint staging and runtime overhead. Real training generally needs substantially more memory than the raw parameter/gradient/Adam-state floor. The 1B template is not guaranteed to fit a particular GPU or train effectively with any particular corpus.

## Pretrain from random initialization

For a first controlled single-GPU server experiment, use the small server template and adjust it to actual GPU memory:

```bash
oryu-train \
  --config configs/server-32m-bf16.yaml \
  --data-dir /data/oryu/tokenized \
  --output-dir /data/oryu/checkpoints
```

For **single-node multi-GPU DDP pretraining**, start one process per GPU with `torchrun`:

```bash
torchrun --standalone --nproc_per_node=4 -m oryu.train \
  --config configs/server-32m-bf16.yaml \
  --data-dir /data/oryu/tokenized \
  --output-dir /data/oryu/checkpoints
```

Replace `4` with the number of GPUs on the node. `training.batch_size` is the per-process batch size, so effective global batch size is `batch_size × grad_accum_steps × GPU_count`. This DDP implementation is single-node only. Distributed resumes must use the same world size to preserve per-rank RNG continuation. Checkpoints must be stored on a filesystem shared by all local ranks.

`precision: bf16` requires BF16-capable CUDA hardware; `precision: fp16` uses CUDA gradient scaling; `precision: "no"` uses full precision. Start with a short, measured run and confirm training/validation loss behavior before scaling.

### Resume after interruption

The `latest/` checkpoint stores model weights, optimizer state, scaler state and RNG state. Resume from that directory and increase `training.max_steps` if continuing beyond the original run:

```bash
oryu-train \
  --config configs/server-32m-bf16.yaml \
  --data-dir /data/oryu/tokenized \
  --output-dir /data/oryu/checkpoints \
  --resume /data/oryu/checkpoints/run-.../latest
```

`best/` and `final/` are inference/export checkpoints, not optimizer-resume checkpoints. Training-state `.pt` files are for trusted Oryu checkpoints only. Keep datasets and checkpoints on persistent storage. Exact bitwise reproducibility across different GPU models, kernels, drivers or PyTorch versions is not guaranteed.

## Evaluate pretraining

Evaluate next-token loss/perplexity on `test.bin` (the preparation pipeline's held-out test split):

```bash
oryu-evaluate-lm \
  --checkpoint /data/oryu/checkpoints/run-.../best \
  --data-dir /data/oryu/tokenized \
  --output /data/oryu/evaluations/pretrain-test.json
```

Perplexity depends on the corpus and tokenizer and is not a reasoning benchmark.

## Supervised fine-tuning

SFT expects JSONL with one JSON object per line:

```json
{"prompt":"What is 2 + 2?","response":"4"}
{"prompt":"Explain a binary search.","response":"A binary search repeatedly halves a sorted search interval..."}
```

Create independent train and validation files. Then:

```bash
oryu-sft-train \
  --checkpoint /data/oryu/checkpoints/run-.../best \
  --tokenizer /data/oryu/tokenized/tokenizer.json \
  --train-jsonl /data/oryu/sft/train.jsonl \
  --validation-jsonl /data/oryu/sft/validation.jsonl \
  --output-dir /data/oryu/sft-run \
  --steps 5000 --batch-size 4 --grad-accum-steps 4
```

SFT is single-process/single-device, uses prompt masking, and stores optimizer state in `latest/`. It currently loads encoded examples into host memory; size the SFT dataset and server RAM accordingly. Resume with `--resume /data/oryu/sft-run/latest` and increase `--steps` to continue.

## Answer-verifiable reasoning post-training (GRPO baseline)

GRPO expects JSONL with one prompt and a deterministic target answer per line:

```json
{"prompt":"What is 12 multiplied by 13? Return the final result.","answer":"156"}
{"prompt":"What is the capital of Japan?","reference":"Tokyo"}
```

Use separate training and validation data. Start from a pretrained/SFT checkpoint:

```bash
oryu-grpo-train \
  --checkpoint /data/oryu/sft-run/best \
  --tokenizer /data/oryu/tokenized/tokenizer.json \
  --train-jsonl /data/oryu/grpo/train.jsonl \
  --validation-jsonl /data/oryu/grpo/validation.jsonl \
  --output-dir /data/oryu/grpo-run \
  --steps 500 --group-size 4 --prompts-per-step 2
```

The trainer samples multiple completions per prompt, scores final answers with exact-match/numeric-tolerance checks, normalizes rewards within each group and applies clipped policy updates. A frozen reference policy is loaded by default when KL regularization is enabled. Set `--kl-coefficient 0` to disable it. This baseline is single-device and appropriate only for tasks with unambiguous, verifiable answers; it is not a general-purpose reward model or open-ended RLHF system. Watch for groups with identical rewards, which provide no group-relative learning signal.

Resume from the GRPO run's `latest/` checkpoint with `--resume`. The GRPO output directory must be empty for a new run; this prevents accidental mixing of separate experiments.

## Evaluate verifiable reasoning tasks

Use a third, untouched JSONL split with `prompt` and `answer` (or `reference`) fields:

```bash
oryu-evaluate \
  --checkpoint /data/oryu/grpo-run/best \
  --tokenizer /data/oryu/tokenized/tokenizer.json \
  --dataset-jsonl /data/oryu/grpo/test.jsonl \
  --output /data/oryu/evaluations/reasoning-test.json
```

The score is exact-answer accuracy on the supplied examples. It is not a broad measure of intelligence or reasoning. Report evaluation size, sampling/decoding settings, answer format and benchmark provenance.

## Hugging Face export

Create a model upload folder after selecting and evaluating the actual checkpoint:

```bash
oryu-export-hf \
  --checkpoint /data/oryu/grpo-run/best \
  --tokenizer /data/oryu/tokenized/tokenizer.json \
  --output-dir /data/oryu/hub-export/Oryu-1B \
  --model-id your-org/Oryu-1B
```

The export contains config, SafeTensors weights, tokenizer files, custom Transformers model/tokenizer code, a model card template and file hashes. Test loading with a compatible Transformers installation and `trust_remote_code=True` before publication. The adapter currently has no KV cache and rejects padded batches. Review custom code before allowing it to run. The generated model card is a template: fill in verified training data, provenance, hardware, tokens, evaluation results, limitations and a separate model-weights/tokenizer license. The source-code license does not automatically license weights or data.

To upload, install the optional Hub dependencies and provide a Hugging Face access token through the `HF_TOKEN` environment variable (do not put tokens in source files or shell history):

```bash
python -m pip install -e ".[hub]"
read -rsp "Hugging Face token: " HF_TOKEN; echo; export HF_TOKEN
oryu-push-hf --folder /data/oryu/hub-export/Oryu-1B \
  --model-id your-org/Oryu-1B --create-repo --private
```

Omit `--private` to create a public repository, and omit `--create-repo` when the destination model repository already exists. Review the exported files and model card before uploading.

## Repository structure

```text
oryu-training-framework/
├── configs/                  # Tiny, server and model-size templates
├── docs/                     # Engineering, server and reasoning guides
├── release/                  # Model-card template and release checklist
├── scripts/                  # Environment setup, diagnostics and DDP smoke test
├── src/oryu/
│   ├── hf/                    # Transformers custom-code adapter
│   ├── reasoning/             # SFT, rewards, GRPO baseline
│   ├── model.py               # Native Oryu Transformer
│   ├── train.py               # Pretraining and single-node DDP
│   ├── prepare_data.py        # Basic corpus/token stream prep
│   ├── evaluate.py             # Exact-answer evaluation
│   ├── evaluate_lm.py          # Held-out perplexity evaluation
│   ├── export_hf.py            # Hugging Face bundle export
│   └── push_hf.py              # Optional Hub upload
├── tests/
├── pyproject.toml
└── README.md
```

## License

Framework source code: Apache-2.0 (see `LICENSE`). Training datasets, tokenizer and released model weights require separate rights/licensing review before publication.
