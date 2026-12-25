"""MOTE_TEST_DEVICE=cpu runs the suite on MLX's CPU backend, for CI machines without a usable GPU."""
import os

if os.environ.get("MOTE_TEST_DEVICE") == "cpu":
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
