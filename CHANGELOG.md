# Changelog

## 1.0.1

- Added `protobuf` to the optional `hub` dependency extra. Transformers may require it when `AutoTokenizer.from_pretrained()` loads exported tokenizer assets. This fixes the Hugging Face integration-test failure when installing `.[dev,hub]`.
- Bumped package metadata and release documentation to v1.0.1.
- Refined public-facing documentation and removed maintainer-specific repository-publishing instructions from the user README.


## 1.0.0

- Established consistent identity: repository/package `oryu-training-framework`, model family `Oryu`, and future model-size release names such as `Oryu-1B`.
- Added single-node DDP pretraining via `torchrun`, per-rank RNG checkpointing, same-world-size resume validation and clean process-group teardown.
- Added SIGTERM handling that requests a resumable checkpoint in pretraining, SFT and GRPO.
- Completed a single-device answer-verifiable GRPO rollout/update baseline with optional reference-policy KL regularization and resumable checkpoints.
- Added a custom-code Hugging Face Transformers adapter, local export manifest and optional authenticated Hub upload command; corrected causal-LM label shifting for standard next-token loss.
- Improved inference prompt BOS handling and return value (new completion only).
- Prevented accidental mixing of separate SFT/GRPO runs in non-empty output directories and reject identical train/validation paths.
- Corrected evaluation BOS preservation for long prompts and fixed DDP teardown behavior discovered by the two-process CPU integration test.
- Added an optional authenticated Hugging Face upload command, improved environment diagnostics when PyTorch is absent, and added citation metadata.
- Aligned server, engineering, reasoning, release and project status documentation with implemented features and explicit limitations.
- Added GRPO no-KL metric and generation CLI regression tests; CI installs the optional Hub extra to exercise Transformers integration.

## 0.3.0

- Added dataset manifest validation and basic exact-duplicate corpus auditing.
- Added held-out JSONL exact-answer evaluation and a Hugging Face export-bundle command.
- Added resumable SFT checkpoints and baseline reasoning utilities.

## 0.2.0

- Added resumable pretraining checkpoints, CUDA mixed precision, server setup guidance and environment diagnostics.
- Removed PyTorch from automatic dependency resolution so the host operator installs an appropriate build.

## 0.1.0

- Initial decoder-only Transformer and basic pretraining pipeline.
- Added tokenizer/data preparation, SFT baseline and reward/GRPO primitives.
