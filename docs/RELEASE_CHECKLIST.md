# Public release checklist

This checklist is for publishing the source framework and, separately, any future trained model. The source framework being v1.0.1 does not imply a model checkpoint is ready for public release.

## Framework source release

- [ ] Complete appropriate name/trademark and repository/organization checks.
- [ ] Confirm source-code license and copyright notices.
- [ ] Run tests on the supported Python/PyTorch matrix, including `python scripts/ddp_smoke_test.py` for two-process CPU DDP.
- [ ] Run the smoke test, build a wheel and verify the release ZIP checksum.
- [ ] Review all configuration defaults and server commands.
- [ ] Publish the `oryu-training-framework` repository and tag the exact source commit.
- [ ] Do not include datasets, checkpoints, secrets, private data or local environment files.

## Dataset and training review for each model

- [ ] Review licenses, terms, permissions, attribution and permitted training uses for every source.
- [ ] Publish dataset manifests and processing/filtering descriptions where permitted.
- [ ] Perform privacy/PII, quality, safety, near-duplicate and benchmark-contamination review.
- [ ] Preserve independent train, validation and final test splits.
- [ ] Record tokenizer hash, parameter count, training tokens/examples, hardware, runtime, configs, seeds and code revision.
- [ ] Preserve training metrics and trusted resumable checkpoints.

## Model distribution

- [ ] Publish a separate Hugging Face repository for each actual model size/variant (for example `Oryu-1B` only after verifying parameter count).
- [ ] Run the exported custom-code Transformers adapter in a clean environment and verify tokenizer/model parity with the native implementation.
- [ ] Complete the model card from `release/README_TEMPLATE.md` with actual results; remove all placeholders.
- [ ] Select and verify separate licenses for weights and tokenizer.
- [ ] Document custom code use (`trust_remote_code=True`), missing KV cache and no padded-batch support.
- [ ] Add held-out language, reasoning, coding, safety and robustness evaluations as appropriate.

## Integrity and claims

- [ ] Make no unsupported capability or benchmark claims.
- [ ] Document intended use, misuse risks, safety limitations and known failure modes.
- [ ] Verify that release artifacts contain no credentials, private data or undeclared local dependencies.
