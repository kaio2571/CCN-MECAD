"""Report Python and PyTorch environment without changing the system."""
from __future__ import annotations

import importlib.util
import platform
import sys


def main() -> int:
    print(f"Python: {sys.version.split()[0]}")
    print(f"Platform: {platform.platform()}")
    if importlib.util.find_spec("torch") is None:
        print("PyTorch: not installed")
        print("Install project dependencies before running experiments.")
        return 1
    import torch
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"CPU threads: {torch.get_num_threads()}")
    print("Standard PyTorch does not expose Vulkan as a general training backend.")
    print("Validate the exact AMD GPU backend/build before selecting a training device.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())