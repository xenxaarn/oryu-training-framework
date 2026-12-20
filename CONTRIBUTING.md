# Contributing

Thanks for considering a contribution. Oryu is an experimental research codebase. Correctness, reproducibility, data responsibility and clear documentation take priority over adding features quickly.

## Development setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## Before opening a pull request

```bash
pytest -v
python scripts/ddp_smoke_test.py
oryu-smoke-test
ruff check src tests scripts
```

Include tests for new behavior and update the relevant documentation. Keep architecture and training configuration changes explicit. Do not commit datasets, model checkpoints, credentials, access tokens, private user information or unreviewed third-party material.

## Research integrity

- Do not introduce pretrained weights into a run described as training from scratch.
- Record random seeds, configurations, software versions, hardware and dataset manifest hashes.
- Do not add data unless its provenance, license/permission basis and allowed uses have been checked.
- Keep final test sets separate from training and model selection.
- Do not publish benchmark results that cannot be reproduced from documented commands and artifacts.
- Clearly label exploratory results, incomplete training infrastructure and known limitations.
