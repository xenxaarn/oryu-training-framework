from __future__ import annotations

import json

import pytest
import torch

from oryu.audit_data import audit_corpus, load_manifest
from oryu.config import ModelConfig
from oryu.evaluate import read_eval_records
from oryu.model import OryuLM


def tiny_model() -> OryuLM:
    return OryuLM(
        ModelConfig(
            vocab_size=32,
            block_size=16,
            d_model=32,
            n_layers=1,
            n_heads=4,
            n_kv_heads=2,
            multiple_of=16,
        )
    )


def test_greedy_generation_is_deterministic() -> None:
    model = tiny_model()
    prompt = torch.tensor([[1, 2, 3]])
    first = model.generate(prompt.clone(), max_new_tokens=3, temperature=0)
    second = model.generate(prompt.clone(), max_new_tokens=3, temperature=0)
    assert torch.equal(first, second)


def test_generation_stops_after_eos_for_single_sequence() -> None:
    model = tiny_model()
    prompt = torch.tensor([[1, 2, 3]])
    # Zero logits make greedy decoding select token 0, which is the EOS token.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    output = model.generate(
        prompt, max_new_tokens=20, temperature=0, eos_token_id=0
    )
    assert output.shape[1] == prompt.shape[1] + 1
    assert output[0, -1].item() == 0


def test_eval_reader_accepts_answer_and_reference_keys(tmp_path) -> None:
    path = tmp_path / "eval.jsonl"
    path.write_text(
        json.dumps({"prompt": "2+2?", "answer": "4"})
        + "\n"
        + json.dumps({"prompt": "3+3?", "reference": "6"})
        + "\n",
        encoding="utf-8",
    )
    records = read_eval_records(path)
    assert records == [{"prompt": "2+2?", "answer": "4"}, {"prompt": "3+3?", "answer": "6"}]


def test_eval_reader_rejects_invalid_jsonl_record(tmp_path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text('{"prompt": "x"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="answer/reference"):
        read_eval_records(path)


def test_dataset_manifest_rejects_template_placeholders(tmp_path) -> None:
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(
        "dataset:\n  name: REPLACE_WITH_NAME\n"
        "sources: []\nprocessing: {}\nsplits: {}\nreview: {}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="placeholder"):
        load_manifest(manifest)


def test_corpus_audit_counts_exact_duplicate_paragraphs(tmp_path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.txt").write_text("Repeated paragraph with enough content to count.\n\nUnique passage.", encoding="utf-8")
    (corpus / "b.txt").write_text("Repeated paragraph with enough content to count.", encoding="utf-8")
    report = audit_corpus(corpus)
    assert report["file_count"] == 2
    assert report["paragraph_count"] == 3
    assert report["exact_duplicate_paragraph_excess"] == 1
