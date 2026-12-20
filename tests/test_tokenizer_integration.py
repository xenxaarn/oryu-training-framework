from __future__ import annotations

import pytest


def test_bpe_tokenizer_and_dataset_preparation_round_trip(tmp_path):
    pytest.importorskip("tokenizers")

    from oryu.prepare_data import prepare_dataset
    from oryu.tokenizer import load_tokenizer

    corpus = tmp_path / "raw"
    corpus.mkdir()
    documents = [
        f"Document {index}. Oryu is an experimental language model training framework. "
        f"This document contains a sample passage about science, mathematics and software."
        for index in range(60)
    ]
    (corpus / "corpus.txt").write_text("\n\n".join(documents), encoding="utf-8")
    output = tmp_path / "prepared"

    prepare_dataset(
        input_path=corpus,
        output_dir=output,
        vocab_size=300,
        validation_fraction=0.1,
        test_fraction=0.1,
        seed=7,
    )

    tokenizer = load_tokenizer(output / "tokenizer.json")
    assert tokenizer.token_to_id("<bos>") is not None
    assert tokenizer.token_to_id("<eos>") is not None
    for split in ("train.bin", "validation.bin", "test.bin"):
        assert (output / split).is_file()
        assert (output / split).stat().st_size > 0
    assert (output / "dataset_info.txt").is_file()
