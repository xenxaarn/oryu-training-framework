# Engineering notes — Oryu Training Framework v1.0.1

## Project identity

- Repository: `oryu-training-framework`
- Python package/CLI namespace: `oryu` / `oryu-*`
- Model family: Oryu
- Future individual checkpoints may be named `Oryu-125M`, `Oryu-1B`, etc., after their parameter counts are measured.

This repository contains the framework, not trained weights. The `oryu-1b-template.yaml` is a roughly 1.058B parameter architecture template, not a trained or released Oryu-1B.

## Architecture

The native model is a decoder-only causal Transformer with byte-level BPE tokenization, rotary positional embeddings, RMSNorm pre-normalization, grouped-query attention, PyTorch scaled-dot-product attention, SwiGLU feed-forward layers and tied token embeddings/output weights. These are established techniques and do not constitute a claim of architectural novelty.

The training code assumes PyTorch 2.3 or newer. PyTorch is installed separately because CPU/CUDA builds are host-specific.

## Pretraining

The pretraining engine supports one process or single-node DDP via `torchrun`. DDP applies only to pretraining. Each rank samples independent sequence windows from the shared memory-mapped token files; gradients are synchronized by PyTorch DDP. Global batch size is per-rank batch size multiplied by gradient accumulation steps and world size.

Optimizer: AdamW with decay/no-decay parameter groups. The learning-rate schedule uses linear warmup followed by cosine decay. Supported mixed precision is CUDA BF16 or FP16; CPU/MPS mixed precision is rejected. FP16 uses a gradient scaler.

`latest/` includes model weights, optimizer, scaler and RNG state. For DDP, RNG state is preserved per rank and a resume is required to use the same world size. `best/` and `final/` contain inference/export weights only. The code attempts safe checkpointing on KeyboardInterrupt and SIGTERM, assuming the process manager sends termination to all local ranks and storage remains available.

The optimizer/checkpoint state is for trusted Oryu-generated files only. SafeTensors is used for model weights. Exact determinism is not guaranteed across devices, driver/library versions or kernel implementations.

## Data processing and governance

The initial adapter reads UTF-8 `.txt` files, splits on blank lines, exact-deduplicates documents after whitespace normalization, makes deterministic train/validation/test splits and trains the tokenizer on the training split only. It writes packed `uint32` token streams.

The manifest auditor validates source/processing/split/review metadata, hashes source files and counts exact duplicate paragraphs. It does not grant rights, perform legal review, detect PII comprehensively, perform near-deduplication, language identification, quality/safety filtering or benchmark contamination analysis. These require separate reviewed procedures and tools before large-scale training.

## SFT

The SFT baseline accepts JSONL `prompt`/`response` records. Prompt tokens are masked from the loss; response tokens and EOS are trained. It is single-process/single-device, holds encoded examples in host memory, and supports optimizer-state checkpoint resumption. It does not provide distributed SFT, packed examples or a high-throughput streaming data loader.

## GRPO baseline

The single-device GRPO baseline accepts JSONL `prompt` with `answer` or `reference`. For each prompt it samples a group of completions, applies a conservative final-answer extractor and exact text/numeric reward, normalizes scores within the group, and performs clipped policy updates. A frozen reference model can supply a sampled-token KL approximation. When KL is disabled, reported KL is zero.

This is not an open-ended reward model or general RLHF stack. Exact-match rewards work only on tasks with deterministic reference answers; they can be gamed and are sensitive to answer formatting. Groups with equal rewards have zero normalized advantages and no policy-learning signal. GRPO does not support DDP in this release.

## Evaluation

The project provides held-out next-token loss/perplexity on `test.bin` and deterministic exact-answer JSONL scoring. Neither metric alone measures general reasoning or model quality. Maintain an untouched test set and report full evaluation setup, dataset provenance and confidence/variance where relevant.

## Hugging Face adapter

The exporter creates a Transformers custom-code repository with `OryuConfig`, `OryuForCausalLM`, `OryuTokenizer`, SafeTensors weights and tokenizer metadata. The adapter uses `trust_remote_code=True`, has no KV cache and rejects padded batches. The Transformers forward method uses the standard causal shift: logits at position t predict labels at t+1. Validate exported models with the optional `hub` dependencies before publishing.

Source-code licensing does not determine dataset, tokenizer or model-weight licensing. Complete the model card and choose a separate weight/tokenizer license before public model publication.

## Scaling boundaries

The framework is appropriate for reproducible experiments and as an extensible code foundation. It is not yet a production-scale foundation-model training platform: no multi-node DDP, FSDP, tensor/pipeline parallelism, distributed SFT/GRPO, optimized streaming SFT, sophisticated reward models, comprehensive data-quality/safety pipeline or inference KV cache is included.
