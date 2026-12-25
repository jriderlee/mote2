"""Mote: lossless speculative decoding for a 4-bit Qwen2.5 coder on Apple Silicon (MLX)."""
import platform
import sys

__version__ = "0.1.0"


def _check_platform() -> None:
    """mote needs Metal: macOS on an Apple Silicon (arm64) Python. Fail early with a clear message."""
    if sys.platform != "darwin":
        raise ImportError(f"mote-mlx runs only on Apple Silicon Macs (MLX + Metal); this is {sys.platform}.")
    if platform.machine() != "arm64":
        raise ImportError("mote-mlx needs an arm64 (Apple Silicon) Python; this one is "
                          f"{platform.machine()} (an Intel Mac, or a Python running under Rosetta).")


_check_platform()

from .engine import MoteMLXEngine, load_mote_mlx  # noqa: E402,F401
