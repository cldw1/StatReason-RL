"""CPU-only, fixed-sample Math-Verify 0.9.0 calibration on MATH train golds."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
import time

from _bootstrap import PROJECT_ROOT
from src.rewards.math_verify_candidate import SymbolicWorker
from src.utils.artifacts import file_sha256, write_json


SOURCE = PROJECT_ROOT / "data/processed/statreason-reference-math-v1"
DEST = PROJECT_ROOT / "outputs/math_verify_reference_v1/audit.json"
PACKAGE = "0.9.0"
ANTLR = "4.13.2"
PER_STRATUM = 4
CASES = (
    ("integer", "12", r"\boxed{12}", False, "correct"),
    ("fraction_decimal", r"\frac{1}{2}", r"\boxed{0.5}", False, "correct"),
    ("fraction_wrong", r"\frac{1}{2}", r"\boxed{0.6}", False, "wrong"),
    ("radical_equal", r"\sqrt{12}", r"\boxed{2\sqrt{3}}", False, "correct"),
    ("radical_wrong", r"\sqrt{12}", r"\boxed{\sqrt{3}}", False, "wrong"),
    ("expanded_polynomial", "2(x+1)", r"\boxed{2x+2}", False, "correct"),
    ("different_polynomial", "2(x+1)", r"\boxed{2x+3}", False, "wrong"),
    ("reordered_set", r"\{1,2\}", r"\boxed{\{2,1\}}", False, "correct"),
    ("different_set", r"\{1,2\}", r"\boxed{\{1,3\}}", False, "wrong"),
    ("different_pair", "(1,2)", r"\boxed{(2,1)}", False, "wrong"),
    ("different_equation", "x=2", r"\boxed{x=3}", False, "wrong"),
    ("missing_box", "12", "The answer is 12.", False, "format_rejected"),
    ("ambiguous_boxes", "12", r"\boxed{12} or \boxed{13}", False, "format_rejected"),
    ("conflicting_suffix", "12", r"\boxed{12}. Actually 13.", False, "format_rejected"),
    ("truncated", "12", r"\boxed{12}", True, "format_rejected"),
)


def load_candidates():
    manifest = json.loads((SOURCE / "manifest.json").read_text(encoding="utf-8"))
    path = SOURCE / "candidates.jsonl"
    if file_sha256(path) != manifest["candidate_sha256"] or manifest["official_test_read"]:
        raise ValueError("Candidate/source identity changed")
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if len(records) != 7500 or any(r["source_split"] != "train" for r in records):
        raise ValueError("Expected only the 7500 official MATH train candidates")
    return records, manifest


def sample_records(records):
    strata = defaultdict(list)
    for r in records:
        if (r["gold_status"] != "unique_box" or r["duplicate_of"] is not None or r["gsm8k_overlap"] or
                r["level"] not in {f"Level {n}" for n in range(1, 6)}):
            continue
        strata[(r["subject"], r["level"], r["answer_kind"])].append(r)
    selected = []
    for key in sorted(strata):
        rows = sorted(strata[key], key=lambda r: hashlib.sha256(("math-verify-v1:" + r["id"]).encode()).hexdigest())
        selected.extend(rows[:PER_STRATUM])
    return selected


def require_environment():
    try:
        packages = {name: version(name) for name in ("math-verify", "antlr4-python3-runtime", "latex2sympy2-extended", "sympy")}
    except PackageNotFoundError as exc:
        raise SystemExit(f"Missing package: {exc}. Install the pinned Math-Verify extra in the isolated CPU environment.")
    if packages["math-verify"] != PACKAGE or packages["antlr4-python3-runtime"] != ANTLR:
        raise SystemExit("Use math-verify[antlr4_13_2]==0.9.0 in the isolated CPU environment.")
    return packages


def audit(selected, manifest):
    packages = require_environment()
    cases, rows = [], []
    start = time.perf_counter()
    with SymbolicWorker(timeout=5.0) as checker:
        for label, gold, completion, truncated, expected in CASES:
            verdict = checker.check(gold, completion, truncated=truncated)
            cases.append(dict(label=label, gold=gold, completion=completion, truncated=truncated, expected=expected,
                              passed=verdict.status == expected, **asdict(verdict)))
        print(f"Known-answer checks: {sum(c['passed'] for c in cases)}/{len(cases)}", flush=True)
        for i, r in enumerate(selected, 1):
            # Passing gold self-comparison only establishes parsing coverage;
            # it is not model accuracy or proof of general verifier correctness.
            verdict = checker.check(r["gold_latex"], r"\boxed{" + r["gold_latex"] + "}")
            rows.append(dict(id=r["id"], subject=r["subject"], level=r["level"], answer_kind=r["answer_kind"],
                             gold_latex=r["gold_latex"], **asdict(verdict)))
            if i % 25 == 0 or i == len(selected):
                print(f"Audited {i}/{len(selected)} MATH golds", flush=True)
    by_kind = defaultdict(Counter)
    by_level = defaultdict(Counter)
    for r in rows:
        by_kind[r["answer_kind"]][r["status"]] += 1
        by_level[r["level"]][r["status"]] += 1
    result = dict(purpose="offline_calibration_not_model_accuracy_not_training_authorization",
                  source_candidate_sha256=manifest["candidate_sha256"], packages=packages,
                  code_sha256={p: file_sha256(PROJECT_ROOT / p) for p in (
                      "scripts/54_audit_math_verify.py", "src/rewards/math_verify_candidate.py")},
                  selected_ids=[r["id"] for r in selected], known_cases=cases,
                  known_cases_passed=sum(c["passed"] for c in cases), known_cases_total=len(cases),
                  status_counts=dict(Counter(r["status"] for r in rows)),
                  by_kind={k: dict(v) for k, v in by_kind.items()}, by_level={k: dict(v) for k, v in by_level.items()},
                  wall_seconds=time.perf_counter()-start, rows=rows,
                  gate="review_required" if not all(c["passed"] for c in cases) else "gold_coverage_measured_needs_review")
    write_json(DEST, result)
    print(json.dumps({k: result[k] for k in ("known_cases_passed", "known_cases_total", "status_counts", "by_kind", "gate", "wall_seconds")}, indent=2))
    print(DEST)


if __name__ == "__main__":
    os.chdir(PROJECT_ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "audit"))
    args = parser.parse_args()
    records, manifest = load_candidates()
    selected = sample_records(records)
    if args.action == "plan":
        print(json.dumps(dict(known_cases=len(CASES), sampled_golds=len(selected), per_stratum=PER_STRATUM,
                              by_kind=dict(Counter(r["answer_kind"] for r in selected)), official_test_read=False,
                              gpu=False), indent=2))
    else:
        audit(selected, manifest)
