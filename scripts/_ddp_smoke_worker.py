"""Two-rank CPU DDP worker used only by the integration test."""
from __future__ import annotations

import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _install_fake_tokenizer() -> None:
    module = types.ModuleType("oryu.tokenizer")

    class FakeTokenizer:
        def get_vocab_size(self) -> int:
            return 64

    module.load_tokenizer = lambda _path: FakeTokenizer()
    sys.modules["oryu.tokenizer"] = module


def main() -> None:
    if len(sys.argv) != 4:
        raise SystemExit("usage: ddp_torchrun_worker.py CONFIG DATA_DIR OUTPUT_DIR")
    _install_fake_tokenizer()
    from oryu.train import train

    train(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))


if __name__ == "__main__":
    main()
