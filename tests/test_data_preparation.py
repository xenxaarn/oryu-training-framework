from __future__ import annotations

from oryu.prepare_data import deduplicate_documents, split_documents


def test_exact_document_deduplication_normalizes_whitespace() -> None:
    documents, removed = deduplicate_documents(
        ["  Same text\nwith lines ", "Same text\nwith lines", "Different passage"]
    )
    assert len(documents) == 2
    assert removed == 1


def test_three_way_split_is_nonempty_disjoint_and_deterministic() -> None:
    docs = [f"document number {index}" for index in range(50)]
    first = split_documents(docs, 0.1, 0.1, seed=12)
    second = split_documents(docs, 0.1, 0.1, seed=12)
    train, validation, test = first
    assert first == second
    assert train and validation and test
    assert not (set(train) & set(validation))
    assert not (set(train) & set(test))
    assert not (set(validation) & set(test))
    assert set(train + validation + test) == set(docs)


def test_single_large_document_gets_character_level_three_way_split() -> None:
    train, validation, test = split_documents(["x" * 1000], 0.1, 0.1, seed=2)
    assert train[0] + validation[0] + test[0] == "x" * 1000
    assert all(len(part[0]) > 0 for part in (train, validation, test))
