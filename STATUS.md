# Oryu Training Framework — v1.0.1 status

## Included capabilities

- Native Oryu decoder-only Transformer with RoPE, RMSNorm, grouped-query attention, scaled dot-product attention, SwiGLU and tied embeddings.
- Byte-level BPE tokenizer training and text-corpus preparation with deterministic train/validation/test splits.
- From-scratch causal pretraining with AdamW, gradient accumulation, warmup/cosine scheduling, mixed precision, validation and resumable checkpoints.
- Single-process pretraining and single-node PyTorch DistributedDataParallel pretraining through `torchrun`.
- Per-rank RNG state for DDP checkpoint continuation and same-world-size resume validation.
- Single-device supervised fine-tuning with prompt-loss masking and resumable optimizer checkpoints.
- Single-device answer-verifiable GRPO baseline with rollout generation, group-relative reward normalization, clipped policy updates and optional reference-policy KL regularization.
- Dataset manifest validation, file hashing and exact-duplicate auditing.
- Held-out language-model perplexity and JSONL exact-answer evaluation.
- Hugging Face Transformers custom-code adapter, export bundle, artifact hashes and optional Hub upload command.
- Model-size/memory estimator, environment diagnostics, model-card template, CI workflow and automated tests.

## Known limitations

- No pretrained Oryu weights, training corpus, trained tokenizer artifacts or benchmark results are included.
- Pretraining DDP is single-node only. Multi-node DDP, FSDP, tensor parallelism and pipeline parallelism are not implemented.
- SFT and GRPO are single-device baselines. SFT loads encoded examples into host memory.
- GRPO supports deterministic exact-answer/numeric rewards; it is not a general-purpose reward model or open-ended RLHF system.
- Dataset tooling does not replace legal review, PII/safety/quality filtering, near-duplicate detection or benchmark-contamination analysis.
- The Hugging Face adapter uses custom code (`trust_remote_code=True`), has no KV cache and currently rejects padded batches.
- Model capability and variant labels such as `Oryu-125M` or `Oryu-1B` must be established from trained checkpoints and documented evaluations.

## Release validation

The source test run completed with **45 passed and 2 skipped** in the available build environment. The skipped tests require `tokenizers` and `transformers`, which were not installed in that environment. The standalone two-process CPU DDP smoke test and data-free model smoke test passed. Hardware-dependent training and real-corpus tokenizer training require validation in the target environment. The CI workflow installs the project and Hub extras and runs the automated test suite.
