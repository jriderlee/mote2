"""Research-side alias for the standalone package's engine (mote-mlx/src/mote_mlx/engine.py),
so the harness and the shipped CLI run the exact same code."""
from mote_mlx.engine import (  # noqa: F401
    DRAFTER_KEYS,
    DRAFTER_PATH,
    EPS,
    MLX_MODEL_ID,
    MLXDrafter,
    MoteMLXEngine,
    generate_mlx_lm_greedy,
    load_drafter,
    load_mote_mlx,
)
