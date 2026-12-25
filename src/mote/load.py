"""Load Qwen + the trained MTP head + the shortlist into a MoteEngine (mirrors milestone8's setup)."""
from __future__ import annotations

from typing import Any, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .core import TokenConditionedMTP, build_freq_shortlist
from .engine import MoteEngine, MTPDrafter

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MTP_CKPT_PATH = "checkpoints/mtp_v2_onpolicy_qwen1_5b.pt"


def load_mote(model_id: str = MODEL_ID, mtp_ckpt: str = MTP_CKPT_PATH, shortlist_tokens: int = 12_288,
              device: Optional[str] = None, dtype: torch.dtype = torch.float16) -> tuple[MoteEngine, Any]:
    device = device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {model_id} onto {device}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model: Any = AutoModelForCausalLM.from_pretrained(model_id)
    model = model.to(device=device, dtype=dtype)
    model.eval()

    print(f"Loading on-policy TokenConditionedMTP from {mtp_ckpt}...")
    ckpt = torch.load(mtp_ckpt, map_location="cpu", weights_only=True)
    mtp = TokenConditionedMTP(hidden_size=int(ckpt["hidden_size"]))
    mtp.load_state_dict(ckpt["state_dict"])
    mtp = mtp.to(device=device, dtype=dtype)
    mtp.eval()

    shortlist_ids, shortlist_weight = build_freq_shortlist(tokenizer, model.lm_head.weight, max_tokens=shortlist_tokens)
    drafter = MTPDrafter(mtp, model.model.embed_tokens, shortlist_ids, shortlist_weight)
    engine = MoteEngine(model, eos_id=tokenizer.eos_token_id, drafter=drafter, device=device, dtype=dtype)
    return engine, tokenizer


def format_mbpp_prompt(tokenizer: Any, task_prompt: str, test_list: list[str], device: Any) -> torch.Tensor:
    example_test = test_list[0] if test_list else ""
    user_msg = (
        f"{task_prompt}\n"
        f"Your code should pass this test:\n{example_test}\n\n"
        "Return ONLY the Python code inside a ```python ... ``` block, with no extra explanation."
    )
    messages = [{"role": "user", "content": user_msg}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tokenizer(text, return_tensors="pt").input_ids.to(device)
