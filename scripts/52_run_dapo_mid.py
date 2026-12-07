"""50-step original-reward DAPO comparison against the frozen GRPO control."""
import argparse
from contextlib import chdir
from importlib import import_module
import json
import os

from _bootstrap import PROJECT_ROOT
from filelock import FileLock

from src.evaluation.gsm8k_reproduction import evaluate, paired_delta, read_json
from src.training.gsm8k_reproduction import snapshot, train_arm
from src.utils.artifacts import file_sha256, write_json


mid = import_module("51_run_reward_v2_mid")
replay = mid.replay
ROOT = PROJECT_ROOT / "outputs/gsm8k_dapo_mid_v1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_mid():
    """Regrade all archived mid-run answers and verify both training arms."""
    settings, view, selected, train = mid.prepare()
    archived = read_json(mid.ROOT / "results.json")
    training = {}
    for name, s in settings.items():
        training[name] = mid.verify_training(mid.ROOT / name / "E0", s, train)
        require(training[name] == archived["training"][name], "Archived training summary differs")
    require(training["v1"]["status"]["initial_adapter_digest"] ==
            training["v2"]["status"]["initial_adapter_digest"], "Different initialization")
    require(training["v1"]["scheduled_ids"] == training["v2"]["scheduled_ids"], "Different question schedule")
    originals = {r["id"]: r for r in selected}
    policies = {}
    for label, name, arm in (("Base", "v1", "Base"), ("E0_V1", "v1", "E0"), ("E0_V2", "v2", "E0")):
        s = settings[name]
        weight = None if arm == "Base" else training[name]["status"]["adapter_sha256"]
        rows = replay.verify_evaluation(mid.ROOT / name, arm, selected, s, weight)
        relaxed, changes = replay.replay_evaluation(rows, originals)
        summary = replay.evaluation_summary(rows, relaxed, changes, s["seed"])
        require(summary == archived["evaluation"][label], "Archived evaluation summary differs")
        policies[label] = (rows, relaxed)
    for i, protocol in enumerate(("v1", "v2")):
        for a, b in (("Base", "E0_V1"), ("Base", "E0_V2"), ("E0_V1", "E0_V2")):
            require(paired_delta(policies[a][i], policies[b][i], settings["v1"]["seed"]) ==
                    archived["paired"][protocol][f"{b}_minus_{a}"], "Archived paired difference differs")
    # Decision was made on the development panel. No official test data is read.
    require(archived["paired"]["v2"]["E0_V1_minus_Base"]["pass_at_1"]["delta_pp"] > 0 and
            archived["evaluation"]["E0_V1"]["v2"]["correct"] >= archived["evaluation"]["E0_V2"]["v2"]["correct"],
            "V1 decision is not supported by the frozen result")
    return settings["v1"], view, selected, train, archived, policies


def prepare():
    values = verify_mid()
    settings, _, selected, _, archived, _ = values
    design = dict(settings=settings, mid_design_sha256=file_sha256(mid.ROOT / "design.json"),
                  mid_results_sha256=file_sha256(mid.ROOT / "results.json"),
                  entrypoint_sha256=file_sha256(__file__),
                  selected_ids=[r["id"] for r in selected],
                  baseline_adapter_sha256=archived["training"]["v1"]["status"]["adapter_sha256"],
                  arm="E4", primary="V2 pass@1: E4 minus E0_V1, same 32 development questions",
                  scope="original V1 reward and prompt; 50 planned optimizer steps; same initialization and sampler seed")
    mid.stable_file(ROOT / "design.json", json.dumps(design, sort_keys=True, indent=2).encode())
    mid.stable_file(ROOT / "identity.json", json.dumps(dict(design=file_sha256(ROOT / "design.json"),
                    settings=settings, arm="E4"), sort_keys=True).encode())
    print(json.dumps(dict(arm="E4", steps=settings["steps"], group_size=settings["group_size"],
                          questions=len(selected), eval_answers=len(selected) * 8,
                          reused_policies=["Base", "E0_V1"],
                          primary_baseline=archived["evaluation"]["E0_V1"]["v2"]["pass_at_1"]), indent=2))
    return values


def run(values):
    settings, view, selected, train, archived, policies = values
    path = snapshot(settings).resolve()
    require(file_sha256(path / "model.safetensors") ==
            "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee", "Unexpected base model")
    os.environ["HF_HOME"] = str(path.parents[3])
    train_arm(ROOT, settings, "E4", path)
    status = read_json(ROOT / "E4/status.json")
    require(status["initial_adapter_digest"] == archived["training"]["v1"]["status"]["initial_adapter_digest"],
            "Different LoRA initialization")
    if status["status"] != "completed" or status["steps"] != settings["steps"]:
        write_json(ROOT / "results.json", dict(status=status, comparison="not_run_unequal_steps"))
        print("E4 did not complete the planned 50 steps; no equal-step comparison was made.", flush=True)
        return
    training = replay.AUDIT_V1.audit_training(ROOT / "E4", settings, "E4", train)
    with chdir(view):
        evaluate(ROOT, settings, "E4")
    rows = replay.verify_evaluation(ROOT, "E4", selected, settings, status["adapter_sha256"])
    relaxed, changes = replay.replay_evaluation(rows, {r["id"]: r for r in selected})
    policies["E4"] = (rows, relaxed)
    evaluation = {name: archived["evaluation"][name] for name in ("Base", "E0_V1")}
    evaluation["E4"] = replay.evaluation_summary(rows, relaxed, changes, settings["seed"])
    paired = {protocol: {f"E4_minus_{a}": paired_delta(policies[a][i], policies["E4"][i], settings["seed"])
                         for a in ("Base", "E0_V1")} for i, protocol in enumerate(("v1", "v2"))}
    write_json(ROOT / "results.json", dict(status=status, training={"E0_V1": archived["training"]["v1"], "E4": training},
               evaluation=evaluation, paired=paired, scope="same 32 development questions; one seed; V1 reward, dual evaluation"))
    print(ROOT / "results.json", flush=True)


if __name__ == "__main__":
    os.chdir(PROJECT_ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "run"])
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(ROOT / ".run.lock"), timeout=0):
        values = prepare()
        if args.action == "run":
            run(values)
