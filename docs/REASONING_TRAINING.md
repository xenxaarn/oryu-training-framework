# Reasoning training guide

## Goal

Develop measurable problem-solving ability through staged training and held-out evaluation. A Transformer architecture or an anime-inspired model name does not create reasoning ability by itself.

## Stage A — General pretraining

Train from random initialization on a documented text corpus. The pretraining objective is causal next-token prediction. Keep a held-out test split and preserve the tokenizer, dataset manifest, code revision, configs, metrics and checkpoints.

The supplied data tooling is a starting point. It performs document splitting and exact deduplication and audits provenance metadata/file hashes. It does not replace license review, PII screening, language/quality filtering, near-deduplication, safety filtering or benchmark-contamination analysis.

## Stage B — Supervised fine-tuning (SFT baseline)

`oryu-sft-train` accepts JSONL records with `prompt` and `response`. Prompt tokens are masked from the loss; response tokens and EOS are optimized. Include correct, diverse examples for mathematics, logic, code, science, explanation and instruction following. Prefer concise, useful solutions with a clear final answer over unnecessarily long textual traces.

This implementation is single-process/single-device, keeps encoded examples in host memory and supports resumable optimizer checkpoints. It does not include distributed SFT, packed training sequences or a streaming loader.

## Stage C — Deterministic verification

`oryu.reasoning.rewards.exact_answer_reward` extracts a final answer and compares normalized text or numeric strings. Use only for tasks with an unambiguous answer. It is not a judge for open-ended explanations, code quality or complex proofs.

For generated code, use a sandbox with strict CPU/memory/time/network restrictions. For math, prefer exact arithmetic or trusted symbolic/numeric checkers. Do not execute untrusted model output on a privileged host.

## Stage D — GRPO baseline

`oryu-grpo-train` is an implemented, single-device GRPO-style baseline for answer-verifiable JSONL tasks:

1. Sample multiple completions for each prompt.
2. Compute final-answer rewards using the exact-answer helper.
3. Normalize rewards within each prompt group.
4. Record old policy log probabilities, and optionally frozen-reference log probabilities.
5. Apply clipped policy updates with an optional sampled-token KL regularizer.
6. Evaluate greedy exact-answer accuracy and save resumable checkpoints.

This is not a general reward model, open-ended preference judge, distributed RLHF stack or production-scale reinforcement-learning system. Exact-match rewards can be gamed; group members with identical reward receive zero group-relative advantage. Monitor reward distributions, validation accuracy, KL behavior and regressions on general language tasks. Start with small, tightly specified problems.

## Stage E — Evaluation gates

Maintain separate train, validation and final test sets. Do not use the final test set for training, hyperparameter tuning or model selection. Track at least:

- Held-out language-model loss/perplexity (corpus/tokenizer dependent).
- Mathematics accuracy by difficulty and answer format.
- Multi-step logic accuracy.
- Code correctness using isolated execution and tests.
- Instruction following and general language quality.
- Factuality, robustness, calibration and refusal behavior.

Record model size, tokenizer, context length, training tokens, data mixture/provenance, hardware, duration, decoding settings, evaluator versions, prompt count and results. Avoid cherry-picked examples and state uncertainty where applicable.

## Release rule

Do not call a checkpoint a reasoning model or claim benchmark capabilities until it has passed documented, untouched evaluations. Publish the model card, intended use, limitations, data and compute summaries, evaluation details, safety considerations and separate model-weight/tokenizer license.
