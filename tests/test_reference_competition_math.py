from src.data.reference_competition_math import audit_rows, inspect_gold, summarize, TRAIN_COUNTS, train_filename


def test_math_source_train_only_and_total():
    assert sum(TRAIN_COUNTS.values()) == 7500
    assert all(train_filename(s).split("/")[1].startswith("train-") for s in TRAIN_COUNTS)


def test_gold_preserves_nested_and_non_scalar_forms():
    assert inspect_gold(r"Thus \boxed{12}.")["numeric_value"] == "12"
    assert inspect_gold(r"\boxed{\frac{1}{2}}")["numeric_value"] == "0.5"
    assert inspect_gold(r"\boxed{\{1,2\}}") == dict(box_count=1, gold_latex=r"\{1,2\}",
        gold_status="unique_box", answer_kind="requires_math_verifier", numeric_value=None)
    assert inspect_gold(r"\boxed{\sqrt{3}}")["answer_kind"] == "requires_math_verifier"


def test_gold_ambiguity_is_explicit():
    assert inspect_gold(r"\boxed{1} then \boxed{2}")["gold_status"] == "multiple_boxes"
    assert inspect_gold(r"\boxed{1} then \boxed{2")["gold_status"] == "incomplete_box"
    assert inspect_gold("No final box")["gold_status"] == "missing_box"


def test_duplicate_and_gsm_overlap_preserved_for_audit():
    rows = [dict(problem="How many?", solution=r"\boxed{4}", level="Level 1", type="Algebra")] * 2
    records = audit_rows("algebra", rows, {"how many?"}, {})
    assert records[1]["duplicate_of"] == records[0]["id"]
    assert all(r["gsm8k_overlap"] and r["purpose"] == "source_audit_only" for r in records)
    assert summarize(records)["duplicate_questions"] == 1
