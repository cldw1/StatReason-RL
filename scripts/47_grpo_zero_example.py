"""Use versioned GSM8K input files with the unmodified pilot trainer and evaluator."""
import argparse
from contextlib import chdir
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
from shutil import copyfile

from _bootstrap import PROJECT_ROOT
from filelock import FileLock

from src.data.schema import question_key
from src.evaluation.gsm8k_reproduction import evaluate, paired_delta, panel, read_json, stable_hash
from src.evaluation.storage import read_predictions
from src.training.gsm8k_reproduction import DATA, checked_rows, read_settings, snapshot, train_arm
from src.utils.artifacts import file_sha256, write_json

PILOT = PROJECT_ROOT / "outputs/gsm8k_reproduction/pilot"
ROOT = PROJECT_ROOT / "outputs/grpo_zero_example_v1"
EXAMPLE_QUESTION = "A tray holds 17 blue counters and 24 red counters. How many counters are on the tray?"
PREFIX = ("Example problem: " + EXAMPLE_QUESTION + "\nExample solution: There are 17 + 24 = 41 counters."
          "\n" + r"\boxed{41}" + "\n\nNow solve this problem:\n")
PANEL_SIZE = 8


def stable_file(path, payload):
    digest = hashlib.sha256(payload).hexdigest()
    if path.exists():
        if file_sha256(path) != digest:
            raise ValueError(f"Experiment input changed: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        temp.write_bytes(payload)
        temp.replace(path)
    return digest


def fresh_panel(train, validation, previous):
    excluded = {question_key(r["question"]) for r in [*train, *previous]}
    eligible = sorted(validation, key=lambda r: stable_hash("grpo-zero-example-v1:" + r["id"]))
    selected = []
    for row in eligible:
        key = question_key(row["question"])
        if key not in excluded:
            selected.append(row)
            excluded.add(key)
        if len(selected) == PANEL_SIZE:
            return selected
    raise ValueError("Not enough distinct validation questions")


def prepare(cfg):
    train = checked_rows("rl", cfg)
    validation = checked_rows("validation", cfg)
    if any(question_key(r["question"]) == question_key(EXAMPLE_QUESTION) for r in [*train, *validation]):
        raise ValueError("Demonstration duplicates a dataset question")
    selected = fresh_panel(train, validation, panel(cfg))
    views = {}
    for name in ("original", "example"):
        s = dict(cfg, eval_questions=PANEL_SIZE)
        for split, rows, field in [("rl", train, "train_sha256"), ("validation", selected, "validation_sha256")]:
            # Both frozen entry points consume these fields; exclude saved SFT transcripts.
            fields = ("source", "split", "id", "question", "answer", "answer_type", "absolute_tolerance",
                      "relative_tolerance", "allow_percentage", "original_solution")
            lines = []
            for row in rows:
                item = {k: row[k] for k in fields}
                if name == "example":
                    item["question"] = PREFIX + item["question"]
                lines.append(json.dumps(item, ensure_ascii=False, sort_keys=True))
            s[field] = stable_file(ROOT / "inputs" / name / DATA / (split + ".jsonl"),
                                   ("\n".join(lines) + "\n").encode())
        views[name] = s
    return views, [r["id"] for r in selected]


def use_pilot_adapter(arm, dest):
    old = PILOT / arm
    dest.mkdir(parents=True, exist_ok=True)
    if read_json(old / "status.json")["adapter_sha256"] != file_sha256(old / "adapter/adapter_model.safetensors"):
        raise ValueError("Pilot adapter hash mismatch")
    for rel in ("adapter/adapter_model.safetensors", "adapter/adapter_config.json", "status.json"):
        target = dest / rel
        target.parent.mkdir(exist_ok=True)
        if not target.exists():
            temp = target.with_suffix(".tmp")
            copyfile(old / rel, temp)
            temp.replace(target)
        if file_sha256(target) != file_sha256(old / rel):
            raise ValueError(f"Control differs from pilot: {target}")


def results(out, arm):
    return read_predictions(out / "evaluation" / arm / "predictions.jsonl")


def main(action):
    cfg = read_settings("pilot")
    source = read_json(PILOT / "identity.json")
    if (cfg != source["settings"] or any(file_sha256(k) != v for k, v in source["files"].items())
            or any(version(k) != v for k, v in source["versions"].items())):
        raise ValueError("Historical pilot configuration, sources or packages differ")
    views, ids = prepare(cfg)
    identity = dict(input_settings=views, selected_ids=ids, pilot_sha256=file_sha256(PILOT / "identity.json"),
                    code=file_sha256(__file__), evaluator=file_sha256("src/evaluation/gsm8k_reproduction.py"),
                    demo=PREFIX, draw_count=8, primary_rl_endpoint="paired E4 minus E0 under original eval prompt")
    stable_file(ROOT / "design.json", json.dumps(identity, indent=2, sort_keys=True).encode())
    if action == "plan":
        print(json.dumps(dict(train_rows=len(checked_rows("rl", cfg)), selected_ids=ids, draws=8)))
        return
    path = snapshot(cfg).resolve()
    if file_sha256(path / "model.safetensors") != "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee":
        raise ValueError("Unexpected base model")
    os.environ["HF_HOME"] = str(path.parents[3])
    if action == "probe":
        outs = {}
        for name, settings in views.items():
            out = ROOT / "probe" / name
            stable_file(out / "identity.json", json.dumps(dict(design=file_sha256(ROOT / "design.json"), prompt=name)).encode())
            with chdir(ROOT / "inputs" / name):
                evaluate(out, settings, "Base")
            outs[name] = out
        summary = {name: read_json(out / "evaluation/Base/metrics.json") for name, out in outs.items()}
        summary["paired"] = paired_delta(results(outs["original"], "Base"), results(outs["example"], "Base"), cfg["seed"])
        for name, out in outs.items():
            # Flag the demonstration number appearing as the unique final answer on non-41 questions.
            from src.rewards.reference_math import verify_boxed_completion
            answers = results(out, "Base")
            wrong_41 = 0
            for row in answers:
                if str(row["gold"]) == "41":
                    continue
                for sample in row["samples"]:
                    diagnostic = verify_boxed_completion(sample["completion"], dict(answer="41", absolute_tolerance=0.,
                            relative_tolerance=0., allow_percentage=False), truncated=sample["truncated"])
                    wrong_41 += int(diagnostic.strict_correct)
            summary[name]["incorrect_demo_value_41"] = wrong_41
        write_json(ROOT / "probe/results.json", summary)
        print(ROOT / "probe/results.json")
        return

    mechanisms = ("E0", "E4")
    # Preserve the original formal run and all pilot checkpoints. Only the training prompts change.
    for kind in ("pilot_control", "example_training"):
        out = ROOT / action / kind
        stable_file(out / "identity.json", json.dumps(dict(design=file_sha256(ROOT / "design.json"),
                    kind=kind, action=action, eval_prompt="original")).encode())
        for arm in mechanisms:
            if kind == "pilot_control":
                if action == "smoke":
                    continue
                use_pilot_adapter(arm, out / arm)
            else:
                settings = views["example"].copy()
                if action == "smoke":
                    settings.update(steps=2, save_every=2)
                with chdir(ROOT / "inputs/example"):
                    train_arm(out, settings, arm, path)
                status = read_json(out / arm / "status.json")
                if status["status"] != "completed" or status["steps"] != settings["steps"]:
                    raise RuntimeError(f"{arm} incomplete: see {out / arm / 'status.json'}")
                if status["initial_adapter_digest"] != read_json(PILOT / arm / "status.json")["initial_adapter_digest"]:
                    raise ValueError("Initial LoRA weights differ from pilot")
            if action == "pilot":
                with chdir(ROOT / "inputs/original"):
                    evaluate(out, views["original"], arm)
    if action == "pilot":
        summary = {}
        for kind in ("pilot_control", "example_training"):
            out = ROOT / action / kind
            summary[kind] = {a: read_json(out / "evaluation" / a / "metrics.json") for a in mechanisms}
            summary[kind]["E4_minus_E0"] = paired_delta(results(out, "E0"), results(out, "E4"), cfg["seed"])
        for arm in mechanisms:
            summary[arm + "_training_prompt_effect"] = paired_delta(results(ROOT / action / "pilot_control", arm),
                    results(ROOT / action / "example_training", arm), cfg["seed"])
        write_json(ROOT / action / "results.json", summary)
        print(ROOT / action / "results.json")


if __name__ == "__main__":
    os.chdir(PROJECT_ROOT)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["plan", "probe", "smoke", "pilot"])
    args = cli.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(ROOT / ".run.lock"), timeout=0):
        main(args.action)
