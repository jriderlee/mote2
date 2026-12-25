"""train_drafter.py end to end on a tiny random model: it learns, and the engine can load what it saves."""
import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from mote.core import TokenConditionedMTP  # noqa: E402

spec = importlib.util.spec_from_file_location("train_drafter", Path(__file__).resolve().parents[1] / "scripts/train_drafter.py")
td = importlib.util.module_from_spec(spec)
spec.loader.exec_module(td)

V = 120


class Tok:
    pad_token_id, eos_token_id, padding_side = 0, 1, "right"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return messages[0]["content"]

    def __call__(self, texts, max_length=128, **kw):
        ids = [[2 + ord(c) % (V - 2) for c in t][:max_length] for t in texts]
        n = max(map(len, ids))
        assert self.padding_side == "left"          # batched generation needs left padding
        return transformers.BatchEncoding({"input_ids": torch.tensor([[0] * (n - len(i)) + i for i in ids]),
                                           "attention_mask": torch.tensor([[0] * (n - len(i)) + [1] * len(i) for i in ids])})


def tiny():
    torch.manual_seed(7)
    return transformers.Qwen2ForCausalLM(transformers.Qwen2Config(
        vocab_size=V, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, tie_word_embeddings=True)).float()


def test_prompts_ask_for_code_only():
    p = td.build_prompts(Tok(), [{"instruction": " Sort a list. ", "input": "[3, 1]"}, {"instruction": "Add.", "input": ""}])
    assert p[0] == f"Sort a list.\n\nInput:\n[3, 1]\n\n{td.CODE_ONLY}" and p[1] == f"Add.\n\n{td.CODE_ONLY}"


def test_trains_and_saves_a_loadable_checkpoint(tmp_path, monkeypatch, capsys):
    import datasets
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: tiny())
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: Tok())
    monkeypatch.setattr(datasets, "load_dataset", lambda *a, **k: [
        {"instruction": "ab" * (1 + i % 5), "input": ""} for i in range(12)])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    args = ["--cache", str(tmp_path / "c.pt"), "--num-prompts", "12", "--gen-batch-size", "4", "--max-new-tokens", "16",
            "--grad-accum", "2", "--epochs", "4"]
    td.main(["--out", str(tmp_path / "a.pt"), *args])
    losses = [float(x.split("loss ")[1].split(" ")[0]) for x in capsys.readouterr().out.splitlines() if x.startswith("epoch")]
    assert losses[-1] < losses[0]
    ck = torch.load(tmp_path / "a.pt", weights_only=True)
    assert (ck["arch"], ck["hidden_size"]) == ("TokenConditionedMTP", 32)
    TokenConditionedMTP(ck["hidden_size"]).load_state_dict(ck["state_dict"])
    td.main(["--out", str(tmp_path / "b.pt"), *args])           # cached answers, same seed
    b = torch.load(tmp_path / "b.pt", weights_only=True)["state_dict"]
    assert b.keys() == ck["state_dict"].keys()
