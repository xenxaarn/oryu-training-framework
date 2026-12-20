"""Generate text from a OryuLM checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file

from oryu.config import ModelConfig
from oryu.model import OryuLM
from oryu.tokenizer import load_tokenizer
from oryu.train import select_device


def generate(
    checkpoint_dir: Path,
    tokenizer_path: Path,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    device_name: str,
    chat_format: bool = False,
) -> str:
    config_path = checkpoint_dir / "config.json"
    weights_path = checkpoint_dir / "model.safetensors"
    for path in (config_path, weights_path, tokenizer_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required file not found: {path}")

    config = ModelConfig.from_file(config_path)
    tokenizer = load_tokenizer(tokenizer_path)
    if tokenizer.get_vocab_size() != config.vocab_size:
        raise ValueError(
            "Tokenizer vocabulary size does not match the checkpoint config. "
            "Use the tokenizer created with this checkpoint."
        )
    device = select_device(device_name)
    model = OryuLM(config).to(device)
    checkpoint_state = load_file(str(weights_path), device="cpu")
    incompatible = model.load_state_dict(checkpoint_state, strict=False)
    allowed_missing = {"lm_head.weight"}  # tied to token_embeddings.weight
    if set(incompatible.missing_keys) != allowed_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            "Checkpoint keys do not match this model implementation: "
            f"missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
        )
    model.eval()

    bos_id = tokenizer.token_to_id("<bos>")
    eos_id = tokenizer.token_to_id("<eos>")
    prompt_text = f"User:\n{prompt.strip()}\n\nAssistant:\n" if chat_format else prompt
    prompt_ids = tokenizer.encode(prompt_text).ids
    if bos_id is not None and (not prompt_ids or prompt_ids[0] != bos_id):
        prompt_ids = [bos_id, *prompt_ids]
    if not prompt_ids:
        raise ValueError("The tokenizer produced no input tokens and has no BOS token.")
    if len(prompt_ids) > config.block_size:
        raise ValueError(
            f"Prompt contains {len(prompt_ids)} tokens, exceeding context length "
            f"{config.block_size}. Shorten the prompt."
        )
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    output_ids = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k if top_k > 0 else None,
        eos_token_id=eos_id,
    )[0].tolist()
    completion_ids = output_ids[len(prompt_ids) :]
    return tokenizer.decode(completion_ids, skip_special_tokens=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=Path("artifacts/data/tokenizer.json"))
    parser.add_argument("--prompt", type=str, default="Hello")
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40, help="Set to 0 to disable top-k filtering.")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--chat-format", action="store_true",
        help="Format the prompt as User/Assistant conversation (recommended after SFT).",
    )
    args = parser.parse_args()
    result = generate(
        args.checkpoint,
        args.tokenizer,
        args.prompt,
        args.max_new_tokens,
        args.temperature,
        args.top_k,
        args.device,
        args.chat_format,
    )
    print(result)


if __name__ == "__main__":
    main()
