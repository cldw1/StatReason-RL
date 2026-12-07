from importlib import import_module
import json
from pathlib import Path

import pytest


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return import_module("48_check_example_pilot"), import_module("49_run_formal_pair")


def test_training_prompt_contrast_is_within_arm_and_pairs_questions(scripts):
    checks, _ = scripts

    def draws(a, b):
        return [dict(id=key, samples=[dict(correct=i < n, format_valid=True, truncated=False,
                    reason="correct" if i < n else "wrong_numeric_answer", tokens=1,
                    rejected_matching_box=False) for i in range(8)]) for key, n in (("first", a), ("second", b))]

    arms = {"pilot_control": {"E0": draws(3, 1), "E4": draws(2, 1)},
            "example_training": {"E0": draws(2, 1), "E4": draws(4, 0)}}
    result = checks.compare(arms, 42)
    assert result["example_training"]["E4_minus_E0"]["pass_at_1"]["delta_pp"] == 6.25
    assert result["E4_training_prompt_effect"]["correct_draws_by_question"] == {"first": [2, 4], "second": [1, 0]}
    assert result["E0_training_prompt_effect"]["pass_at_1"]["delta_pp"] == -6.25
    arms["example_training"]["E4"].reverse()
    with pytest.raises(ValueError, match="paired"):
        checks.compare(arms, 42)


def test_staged_formal_plan_preserves_original_paths_and_does_not_start_training(scripts, tmp_path, monkeypatch):
    checks, stage = scripts
    cfg = stage.read_settings("pilot")
    first = [dict(id=f"first-{i}") for i in range(8)]
    previous = [dict(id=f"previous-{i}") for i in range(12)]
    monkeypatch.setattr(checks, "confirm_design", lambda: (cfg, {}, first, previous))
    monkeypatch.setattr(stage.pilot, "ROOT", tmp_path)
    monkeypatch.setattr(stage.pilot, "PILOT", tmp_path)
    monkeypatch.setattr(stage, "DEV", tmp_path / "dev")
    monkeypatch.setattr(stage.subprocess, "run", lambda *a, **kw: pytest.fail("Unexpected subprocess in plan"))
    (tmp_path / "design.json").write_text("{}", encoding="utf-8")
    (tmp_path / "identity.json").write_text('{"files":{}}', encoding="utf-8")
    stage.main(False)
    frozen = json.loads((stage.DEV / "design.json").read_text())
    assert frozen["development_ids"] == [r["id"] for r in first + previous]
    assert frozen["training"] == stage.read_settings("formal")
    assert stage.training_command("train", "E4")[-5:] == ["train", "--profile", "formal", "--arm", "E4"]
    assert "--output" not in stage.training_command("train", "E0")
    cfg["temperature"] += 0.1
    with pytest.raises(ValueError, match="differs"):
        stage.main(False)
