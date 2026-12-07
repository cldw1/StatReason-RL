import importlib

from src.rewards.reference_math import PROTOCOL as V1
from src.rewards.reference_math_v2 import PROTOCOL as V2
from src.training.gsm8k_reproduction import BoxedReward
from src.training.gsm8k_reward_mid import VersionedBoxedReward


def test_two_arms_change_only_binary_verdict_and_keep_both_metrics():
    records = {"q": dict(question="How many toys?", answer="10", absolute_tolerance=0, relative_tolerance=0)}
    completions = [r"\boxed{10} dollars.", r"\boxed{10}", r"\boxed{9} dollars", r"\boxed{10} toys"]
    ids = [[3, 9], [3, 9], [3, 9], [3, 3]]
    keys = ["q"] * 4
    frozen = BoxedReward(records, 9, dict(max_tokens=4, soft_buffer=2), False)
    original = VersionedBoxedReward(records, 9, V1)
    new = VersionedBoxedReward(records, 9, V2)
    assert original(completions, ids, keys) == frozen(completions, ids, keys) == [0., 1., 0., 0.]
    assert new(completions, ids, keys) == [1., 1., 0., 0.]
    for old, v1, v2 in zip(frozen.samples, original.samples, new.samples, strict=True):
        assert all(v1[k] == value for k, value in old.items())
        assert v1["v1_correct"] == v2["v1_correct"] and v1["v2_correct"] == v2["v2_correct"]


def test_fresh_panel_excludes_train_and_development_questions(monkeypatch):
    import sys
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    script = importlib.import_module("51_run_reward_v2_mid")
    monkeypatch.setattr(script, "PANEL_SIZE", 3)
    make = lambda i: {"id": str(i), "question": f"How many objects in group {i}?"}
    train = [make(0)]
    used = [make(1)]
    validation = [make(i) for i in range(7)] + [{"id": "duplicate", "question": make(1)["question"]}]
    selected = script.fresh_questions(train, validation, used)
    assert selected == script.fresh_questions(train, validation[::-1], used)
    assert len({r["question"] for r in selected}) == 3
    assert not {r["id"] for r in selected} & {"0", "1", "duplicate"}


def test_native_trl_cpu_consumes_selected_v2_reward(tmp_path):
    from datasets import Dataset
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    from trl import GRPOConfig, GRPOTrainer

    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel(
        {"[PAD]": 0, "[EOS]": 1, "[UNK]": 2, "question": 3}, unk_token="[UNK]")),
        pad_token="[PAD]", eos_token="[EOS]", unk_token="[UNK]")
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=4, hidden_size=8, intermediate_size=16,
        num_hidden_layers=1, num_attention_heads=1, num_key_value_heads=1, pad_token_id=0, eos_token_id=1))
    reward = VersionedBoxedReward({"q": dict(answer="10", absolute_tolerance=0, relative_tolerance=0)}, 1, V2)
    args = GRPOConfig(output_dir=str(tmp_path / "trl"), use_cpu=True, bf16=False, fp16=False,
        report_to="none", num_generations=2, per_device_train_batch_size=1, gradient_accumulation_steps=2,
        beta=0., loss_type="grpo", scale_rewards="group", gradient_checkpointing=False, max_steps=2,
        max_completion_length=8)
    trainer = GRPOTrainer(model=model, args=args, processing_class=tokenizer, reward_funcs=[reward],
                         train_dataset=Dataset.from_list([{"prompt": "question", "record_id": "q"}]))
    result = trainer._calculate_rewards([{"record_id": "q"}] * 2, ["question"] * 2,
                                        [r"\boxed{10} dollars", r"\boxed{9} dollars"], [[3, 1], [3, 1]])
    assert result.cpu().tolist() == [[1.], [0.]]
    assert reward.samples[0]["v1_correct"] is False and reward.samples[0]["v2_correct"] is True
