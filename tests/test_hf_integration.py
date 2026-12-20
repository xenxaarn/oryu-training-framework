from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F


def test_export_loads_through_transformers_and_uses_shifted_causal_loss(tmp_path):
    pytest.importorskip("transformers")
    pytest.importorskip("tokenizers")

    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from oryu.config import ModelConfig
    from oryu.export_hf import export_checkpoint
    from oryu.model import OryuLM
    from oryu.train import save_checkpoint

    corpus = tmp_path / "tokenizer-corpus.txt"
    corpus.write_text(
        "The quick brown fox solves a small reasoning problem.\n"
        "Language models predict one token at a time.\n" * 10,
        encoding="utf-8",
    )
    backend = Tokenizer(models.BPE(unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=300,
        min_frequency=1,
        special_tokens=["<pad>", "<unk>", "<bos>", "<eos>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    backend.train([str(corpus)], trainer)
    tokenizer_path = tmp_path / "tokenizer.json"
    backend.save(str(tokenizer_path))
    vocab_size = backend.get_vocab_size()

    config = ModelConfig(
        vocab_size=vocab_size,
        block_size=64,
        d_model=32,
        n_layers=1,
        n_heads=4,
        n_kv_heads=2,
        multiple_of=16,
    )
    checkpoint = tmp_path / "checkpoint"
    save_checkpoint(OryuLM(config), config, checkpoint, step=1, validation_loss=2.0)
    export_dir = export_checkpoint(
        checkpoint, tokenizer_path, tmp_path / "hub-export", "test-org/oryu-test"
    )

    tokenizer = AutoTokenizer.from_pretrained(str(export_dir), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(str(export_dir), trust_remote_code=True)
    tokens = tokenizer("A small test", return_tensors="pt").input_ids
    assert tokens[0, 0].item() == tokenizer.bos_token_id
    labels = tokens.clone()
    outputs = model(input_ids=tokens, labels=labels)
    expected = F.cross_entropy(
        outputs.logits[..., :-1, :].contiguous().view(-1, config.vocab_size),
        labels[..., 1:].contiguous().view(-1),
    )
    assert torch.allclose(outputs.loss, expected, atol=1e-6)
    generated = model.generate(tokens, max_new_tokens=2, do_sample=False)
    assert generated.shape[1] == tokens.shape[1] + 2
