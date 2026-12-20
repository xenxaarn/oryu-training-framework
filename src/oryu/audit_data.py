"""Audit corpus files and a dataset provenance manifest before training.

This tool detects missing/placeholder provenance fields and exact duplicate
paragraphs. It does NOT determine legal rights, detect all PII, or replace human
quality, safety, license and contamination review.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


PLACEHOLDERS = ("REPLACE_WITH", "YYYY-MM-DD", "example.org")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _find_placeholders(value: Any, location: str = "manifest") -> list[str]:
    found: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            found.extend(_find_placeholders(child, f"{location}.{key}"))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found.extend(_find_placeholders(child, f"{location}[{index}]"))
    elif isinstance(value, str) and any(marker in value for marker in PLACEHOLDERS):
        found.append(location)
    return found


def load_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("dataset"), dict):
        raise ValueError("Manifest must contain a top-level 'dataset' mapping.")
    for section in ("sources", "processing", "splits", "review"):
        if section not in data:
            raise ValueError(f"Manifest is missing required section: {section}")
    placeholders = _find_placeholders(data)
    if placeholders:
        preview = ", ".join(placeholders[:12])
        raise ValueError(f"Manifest still has placeholder values at: {preview}")
    if not isinstance(data["sources"], list) or not data["sources"]:
        raise ValueError("Manifest must document at least one source.")
    for index, source in enumerate(data["sources"], 1):
        if not isinstance(source, dict):
            raise ValueError(f"sources[{index}] must be a mapping.")
        for field in ("name", "license", "permission_basis", "allowed_uses"):
            if not source.get(field):
                raise ValueError(f"sources[{index}] is missing {field!r}.")
    return data


def audit_corpus(input_path: Path) -> dict[str, Any]:
    files = sorted([input_path] if input_path.is_file() else input_path.rglob("*.txt"))
    files = [path for path in files if path.is_file() and path.suffix.lower() == ".txt"]
    if not files:
        raise FileNotFoundError(f"No .txt corpus files found at {input_path}.")

    paragraph_hashes: Counter[str] = Counter()
    paragraph_count = 0
    empty_paragraphs = 0
    character_count = 0
    short_paragraphs = 0
    file_records = []
    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        character_count += len(text)
        paragraphs = [part.strip() for part in text.split("\n\n")]
        for paragraph in paragraphs:
            if not paragraph:
                empty_paragraphs += 1
                continue
            paragraph_count += 1
            if len(paragraph) < 80:
                short_paragraphs += 1
            digest = hashlib.sha256(paragraph.encode("utf-8")).hexdigest()
            paragraph_hashes[digest] += 1
        file_records.append(
            {
                "path": str(path.resolve()),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )

    duplicate_excess = sum(count - 1 for count in paragraph_hashes.values() if count > 1)
    return {
        "files": file_records,
        "file_count": len(file_records),
        "total_bytes": sum(record["bytes"] for record in file_records),
        "character_count": character_count,
        "paragraph_count": paragraph_count,
        "empty_paragraph_count": empty_paragraphs,
        "paragraphs_under_80_chars": short_paragraphs,
        "unique_paragraph_count": len(paragraph_hashes),
        "exact_duplicate_paragraph_excess": duplicate_excess,
    }


def run_audit(input_path: Path, manifest_path: Path, output_path: Path) -> dict[str, Any]:
    manifest = load_manifest(manifest_path)
    corpus = audit_corpus(input_path)
    report = {
        "project": "Oryu",
        "audit_version": "0.1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest": str(manifest_path.resolve()),
        "dataset_name": manifest["dataset"].get("name"),
        "dataset_version": manifest["dataset"].get("version"),
        "legal_review_status": manifest["review"].get("legal_review_status"),
        "privacy_review_status": manifest["review"].get("privacy_review_status"),
        "corpus": corpus,
        "manual_review_required": [
            "Confirm licenses and permissions for every source and intended training use.",
            "Review sensitive/private information and applicable privacy obligations.",
            "Review quality, safety, language balance and benchmark contamination.",
            "Create and preserve an untouched test split separate from training and validation.",
        ],
        "limitations": [
            "Exact duplicate detection is paragraph-level only.",
            "No near-duplicate, PII, harmful-content, license or contamination detector is provided.",
            "A successful audit is not legal approval or proof of dataset quality.",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Files: {corpus['file_count']:,}")
    print(f"Paragraphs: {corpus['paragraph_count']:,}")
    print(f"Exact duplicate paragraph excess: {corpus['exact_duplicate_paragraph_excess']:,}")
    print(f"Audit report: {output_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="A .txt file or directory of .txt files.")
    parser.add_argument("--manifest", type=Path, required=True, help="Completed dataset manifest YAML.")
    parser.add_argument("--output", type=Path, default=Path("artifacts/data_audit.json"))
    args = parser.parse_args()
    run_audit(args.input, args.manifest, args.output)


if __name__ == "__main__":
    main()
