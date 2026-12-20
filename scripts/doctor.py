"""Print runtime and accelerator details for an Oryu training environment."""

from __future__ import annotations

import importlib.metadata
import platform
import sys


def main() -> int:
    print(f"Python: {sys.version.split()[0]}")
    print(f"Platform: {platform.platform()}")
    try:
        import numpy
    except ImportError:
        print("NumPy: NOT INSTALLED (install the project dependencies first)")
    else:
        print(f"NumPy: {numpy.__version__}")

    try:
        import torch
    except ImportError:
        print("PyTorch: NOT INSTALLED")
        print(
            "Install the CPU/CUDA PyTorch build for this host using the official selector: "
            "https://pytorch.org/get-started/locally/"
        )
        return 2

    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA runtime reported by PyTorch: {torch.version.cuda}")
        print(f"GPU count: {torch.cuda.device_count()}")
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            memory_gib = properties.total_memory / (1024**3)
            print(f"GPU {index}: {properties.name} ({memory_gib:.1f} GiB)")
        print(f"BF16 supported: {torch.cuda.is_bf16_supported()}")
    if hasattr(torch.backends, "mps"):
        print(f"Apple MPS available: {torch.backends.mps.is_available()}")
    print(f"CPU threads: {torch.get_num_threads()}")

    for distribution in ("oryu-training-framework", "tokenizers", "safetensors", "PyYAML"):
        try:
            version = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            version = "not installed"
        print(f"{distribution}: {version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
