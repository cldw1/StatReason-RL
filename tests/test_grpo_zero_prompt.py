import pytest
from importlib import import_module
from pathlib import Path

from src.evaluation.grpo_zero_prompt import explicit_prompt, grade, paired_accuracy, summarize


RECORD = dict(id="q", question="What is six plus one?", answer="7", absolute_tolerance=0.,
              relative_tolerance=0., allow_percentage=False, answer_type="scalar")


def test_instruction_uses_question_only():
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs == dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
            return messages[0]["content"]

        def encode(self, text, **kwargs):
            return text.split()

    record = {**RECORD, "answer": "SECRET_GOLD", "original_solution": "SECRET_SOLUTION"}
    prompt = explicit_prompt(Tokenizer(), record, 1024)
    assert record["question"] in prompt and "SECRET" not in prompt
    with pytest.raises(ValueError, match="limit"):
        explicit_prompt(Tokenizer(), record, 2)


def test_scalar_diagnostic_never_converts_rejected_text_into_credit():
    for text, truncated, strict, diagnostic in [
        (r"\boxed{7}", False, True, False), (r"\boxed{7} apples", False, False, True),
        (r"\boxed{7} and \boxed{7}", False, False, False),
        (r"\boxed{7}", True, False, False), (r"\boxed{6} apples", False, False, False),
    ]:
        score = grade(text, RECORD, truncated)
        assert (score["correct"], score["nonterminal_match"]) == (strict, diagnostic)


def test_paired_question_level_summary():
    good = dict(tokens=1, **grade(r"\boxed{7}", RECORD, False))
    bad = dict(tokens=2, **grade(r"\boxed{6}", RECORD, False))
    old = [dict(id="a", samples=[good, bad]), dict(id="b", samples=[bad, bad])]
    new = [dict(id="a", samples=[good, good]), dict(id="b", samples=[bad, bad])]
    assert summarize(old, 2)["mixed_correctness_groups"] == 1
    assert summarize(new, 2)["generated_tokens"] == 6
    assert paired_accuracy(old, new, 42)["delta_pp"] == 25.
    with pytest.raises(ValueError, match="IDs"):
        paired_accuracy(old, new[::-1], 42)


def test_replay_keeps_format_only_variance_separate(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    replay = import_module("46_replay_grpo_zero_reward").replay
    samples = []
    for text, truncated in [(r"\boxed{6}", False), ("6", False), (r"\boxed{7}", True)]:
        v = grade(text, RECORD, truncated)
        samples.append(dict(completion=text, truncated=truncated, strict=v["correct"],
                            format_valid=v["format_valid"], reward=0.))
    counts = replay([dict(id="q", mixed=False, samples=samples)], {"q": RECORD})
    assert counts["raw_mixed"] == 0 and counts["format_only_groups"] == 1
    assert counts["wrong_answers_receiving_bonus"] == 1


def test_group_size_replay_compares_both_halves_at_equal_cost(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    replay = import_module("46_replay_grpo_zero_reward").group_size_replay
    good = dict(completion=r"\boxed{7}", correct=True, tokens=3, truncated=False)
    bad = dict(completion=r"\boxed{6}", correct=False, tokens=2, truncated=False)
    result = replay([dict(id="q", samples=[good] * 4 + [bad] * 4)], [RECORD])
    assert result["eight"]["tokens"] == result["two_fours"]["tokens"] == 20
    assert result["eight"]["mixed"] == 1 and result["two_fours"]["mixed"] == 0


def test_versioned_gsm8k_views_preserve_ids_gold_and_disjoint_panel(tmp_path, monkeypatch):
    from src.data.storage import read_jsonl
    from src.training.gsm8k_reproduction import DATA, read_settings
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    run = import_module("47_grpo_zero_example")
    monkeypatch.setattr(run, "ROOT", tmp_path)
    s = read_settings("pilot")
    views, ids = run.prepare(s)
    assert not set(ids).intersection(r["id"] for r in run.panel(s))
    assert len(set(ids)) == run.PANEL_SIZE
    for split in ("rl", "validation"):
        pairs = [read_jsonl(tmp_path / "inputs" / name / DATA / f"{split}.jsonl") for name in views]
        for a, b in zip(*pairs, strict=True):
            assert {**a, "question": run.PREFIX + a["question"]} == b
    assert run.prepare(s) == (views, ids)
    path = tmp_path / "inputs" / "example" / DATA / "validation.jsonl"
    path.write_bytes(b"broken")
    with pytest.raises(ValueError, match="input changed"):
        run.prepare(s)
