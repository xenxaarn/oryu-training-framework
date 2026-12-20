"""Train a tokenizer and create packed train/validation token streams from .txt files."""

from __future__ import annotations

import argparse
import hashlib
import random
from pathlib import Path

import numpy as np


def collect_text_files(input_path: Path) -> list[Path]:
    if input_path.is_file() and input_path.suffix.lower() == ".txt":
        return [input_path]
    if input_path.is_dir():
        files = sorted(path for path in input_path.rglob("*.txt") if path.is_file())
        if files:
            return files
    raise FileNotFoundError(
        f"No .txt files found at {input_path}. Provide a text file or a directory of .txt files."
    )


def load_documents(files: list[Path]) -> list[str]:
    documents: list[str] = []
    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        documents.extend(part.strip() for part in text.split("\n\n") if part.strip())
    if not documents:
        raise ValueError("The input text files are empty.")
    return documents


def deduplicate_documents(documents: list[str]) -> tuple[list[str], int]:
    """Remove exact duplicates after whitespace normalization, preserving first occurrence."""
    seen: set[str] = set()
    unique: list[str] = []
    duplicates = 0
    for document in documents:
        normalized = "\n".join(line.strip() for line in document.splitlines()).strip()
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        if digest in seen:
            duplicates += 1
            continue
        seen.add(digest)
        unique.append(document.strip())
    return unique, duplicates


def split_documents(
    documents: list[str],
    validation_fraction: float,
    test_fraction: float = 0.02,
    seed: int = 1337,
) -> tuple[list[str], list[str], list[str]]:
    """Deterministically split documents into disjoint train/validation/test sets."""
    if not 0.0 < validation_fraction < 0.5:
        raise ValueError("validation_fraction must be greater than 0 and less than 0.5.")
    if not 0.0 < test_fraction < 0.5 or validation_fraction + test_fraction >= 0.5:
        raise ValueError("validation_fraction + test_fraction must be less than 0.5.")
    if not documents:
        raise ValueError("At least one document is required.")

    if len(documents) < 3:
        combined = "\n\n".join(document.strip() for document in documents)
        if len(combined) < 3:
            raise ValueError("Corpus is too small to create three non-empty splits.")
        train_end = max(1, int(len(combined) * (1.0 - validation_fraction - test_fraction)))
        validation_end = max(train_end + 1, int(len(combined) * (1.0 - test_fraction)))
        validation_end = min(validation_end, len(combined) - 1)
        if train_end >= validation_end:
            raise ValueError("Corpus is too small to create three non-empty splits.")
        return (
            [combined[:train_end]],
            [combined[train_end:validation_end]],
            [combined[validation_end:]],
        )

    shuffled = list(documents)
    random.Random(seed).shuffle(shuffled)
    validation_count = max(1, round(len(shuffled) * validation_fraction))
    test_count = max(1, round(len(shuffled) * test_fraction))
    while validation_count + test_count >= len(shuffled):
        if validation_count >= test_count and validation_count > 1:
            validation_count -= 1
        elif test_count > 1:
            test_count -= 1
        else:
            raise ValueError("Need at least three documents to create non-empty splits.")
    validation = shuffled[:validation_count]
    test = shuffled[validation_count : validation_count + test_count]
    train = shuffled[validation_count + test_count :]
    return train, validation, test


def write_text_file(documents: list[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join(documents), encoding="utf-8")


def encode_documents(documents: list[str], tokenizer, output_path: Path) -> int:
    bos_id = tokenizer.token_to_id("<bos>")
    eos_id = tokenizer.token_to_id("<eos>")
    if bos_id is None or eos_id is None:
        raise RuntimeError("Tokenizer is missing required <bos> or <eos> tokens.")

    token_ids: list[int] = []
    for document in documents:
        token_ids.append(bos_id)
        token_ids.extend(tokenizer.encode(document).ids)
        token_ids.append(eos_id)
    if not token_ids:
        raise ValueError(f"No tokens were produced for {output_path}.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.asarray(token_ids, dtype=np.uint32).tofile(output_path)
    return len(token_ids)


def prepare_dataset(
    input_path: Path,
    output_dir: Path,
    vocab_size: int,
    validation_fraction: float,
    test_fraction: float = 0.02,
    seed: int = 1337,
    deduplicate: bool = True,
) -> None:
    files = collect_text_files(input_path)
    documents = load_documents(files)
    original_document_count = len(documents)
    duplicate_count = 0
    if deduplicate:
        documents, duplicate_count = deduplicate_documents(documents)
    train_documents, validation_documents, test_documents = split_documents(
        documents, validation_fraction, test_fraction, seed
    )

    from oryu.tokenizer import SPECIAL_TOKENS, train_bpe_tokenizer

    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_training_file = output_dir / "tokenizer_training.txt"
    write_text_file(train_documents, tokenizer_training_file)

    tokenizer_path = output_dir / "tokenizer.json"
    tokenizer = train_bpe_tokenizer(
        [tokenizer_training_file], tokenizer_path, vocab_size=vocab_size
    )
    train_count = encode_documents(train_documents, tokenizer, output_dir / "train.bin")
    validation_count = encode_documents(
        validation_documents, tokenizer, output_dir / "validation.bin"
    )
    test_count = encode_documents(test_documents, tokenizer, output_dir / "test.bin")

    metadata = (
        f"dataset_split_seed: {seed}\n"
        f"vocab_size: {tokenizer.get_vocab_size()}\n"
        f"special_tokens: {', '.join(SPECIAL_TOKENS)}\n"
        f"train_tokens: {train_count}\n"
        f"validation_tokens: {validation_count}\n"
        f"test_tokens: {test_count}\n"
        f"source_files: {len(files)}\n"
        f"input_documents: {original_document_count}\n"
        f"exact_duplicate_documents_removed: {duplicate_count}\n"
        f"train_documents: {len(train_documents)}\n"
        f"validation_documents: {len(validation_documents)}\n"
        f"test_documents: {len(test_documents)}\n"
    )
    (output_dir / "dataset_info.txt").write_text(metadata, encoding="utf-8")
    print(f"Tokenizer saved to: {tokenizer_path}")
    print(f"Training tokens: {train_count:,}")
    print(f"Validation tokens: {validation_count:,}")
    print(f"Held-out test tokens: {test_count:,}")
    print(f"Exact duplicate documents removed: {duplicate_count:,}")
    print(f"Dataset output: {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="A .txt file or directory of .txt files.")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/data"))
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--validation-fraction", type=float, default=0.02)
    parser.add_argument("--test-fraction", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--no-deduplicate", action="store_true", help="Keep exact duplicate documents.")
    args = parser.parse_args()
    prepare_dataset(
        args.input, args.output_dir, args.vocab_size, args.validation_fraction,
        args.test_fraction, args.seed, deduplicate=not args.no_deduplicate,
    )


if __name__ == "__main__":
    main()
