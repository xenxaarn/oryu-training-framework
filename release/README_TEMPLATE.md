# Oryu-[SIZE]

> Replace every placeholder before publication. Do not publish unverified capability or benchmark claims.

## Model details

- **Model family:** Oryu
- **Model variant:** Oryu-[SIZE]
- **Developer:** [publisher / organization]
- **Architecture:** Decoder-only Transformer (RoPE, RMSNorm, GQA, SwiGLU)
- **Parameters:** [measured parameter count]
- **Context length:** [measured/configured context length]
- **Tokenizer:** [tokenizer name, vocabulary size and SHA-256]
- **Model format:** SafeTensors
- **Transformers loading:** Custom repository code (`trust_remote_code=True`)
- **Model-weight license:** [confirmed license]

## Summary

[Describe only what this exact checkpoint has actually been trained and evaluated to do.]

## Training

- **Initialization:** [Confirm random initialization or describe otherwise]
- **Pretraining datasets:** [Names, versions, sources and license/permission details]
- **Post-training datasets:** [Names and provenance]
- **Training tokens / examples:** [Measured counts]
- **Training compute:** [Hardware, duration, GPU count and parallelism]
- **Training code revision:** [Git commit and framework release]
- **Tokenizer:** [Training procedure and artifact hash]

## Evaluation

[Document benchmark versions, prompts, metrics, decoding settings, sample counts, exact results, uncertainty and limitations. Include held-out test methodology.]

## Intended use

[Specify supported use cases and restrictions.]

## Limitations and risks

[Describe factuality, reasoning, language, bias, safety, privacy, domain and robustness limitations. Note that the current adapter has no KV cache and rejects padded batches.]

## Usage

[Provide tested installation and inference commands. Link to the exact source revision. Note that `trust_remote_code=True` executes repository Python code, which users should inspect.]

## Citation

[Provide a citation if applicable.]
