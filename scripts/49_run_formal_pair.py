"""Run the original 200-step E0/E4 arms and compare them on the same 20 development questions."""
import argparse
from contextlib import chdir
from importlib import import_module
import json
import os
from statistics import mean
import subprocess
import sys

from _bootstrap import PROJECT_ROOT
from filelock import FileLock

from src.evaluation.gsm8k_reproduction import evaluate, paired_delta, pass_metrics, read_json, training_series
from src.training.gsm8k_reproduction import checked_rows, read_settings
from src.utils.artifacts import file_sha256, write_json

checks = import_module("48_check_example_pilot")
pilot = checks.pilot
FORMAL = PROJECT_ROOT / "outputs/gsm8k_reproduction/formal"
DEV = PROJECT_ROOT / "outputs/gsm8k_formal_pair_dev"


def training_command(action, arm=None):
    cmd = [sys.executable, str(PROJECT_ROOT / "scripts/43_reproduce_gsm8k.py"), action, "--profile", "formal"]
    return cmd if arm is None else cmd + ["--arm", arm]


def plot_mechanisms(root, dest, reuse):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(2, 2, figsize=(10, 6.3), layout="constrained")
    for arm, color in zip(checks.ARMS, ("#206d85", "#b24f33"), strict=True):
        groups, trace, _ = training_series(root / arm)
        for ax, metric in zip((axes[0, 0], axes[0, 1], axes[1, 0]),
                              ("entropy", "kl", "clip_ratio/high_mean"), strict=True):
            ax.plot([m["step"] for m in trace], [m[metric] for m in trace], color=color, label=arm, lw=1.1)
        # Take only the original attempt for each scheduled question, before online resampling.
        first_attempts = [g for g in groups if g["attempt"] == 1]
        blocks = [first_attempts[i:i + 10] for i in range(0, len(first_attempts), 10)]
        axes[1, 1].plot([block[-1]["step"] + reuse for block in blocks],
                         [mean(not g["mixed"] for g in block) for block in blocks],
                         color=color, marker="o", label=arm)
    for ax, title in zip(axes.flat, ("Policy entropy (nats)", "KL to frozen initializer", "Upper clip fraction",
                                     "Zero-variance first attempts (10-question blocks)"), strict=True):
        ax.set(xlabel="Optimizer step", title=title)
        ax.grid(alpha=.2)
    axes[0, 0].legend(frameon=False)
    axes[1, 0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1, 1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1, 1].set_ylim(-.03, 1.03)
    fig.savefig(dest, dpi=160)
    plt.close(fig)


def main(run):
    baseline, design, first, previous = checks.confirm_design()
    formal = read_settings("formal")
    # The three knobs below select a budget or evaluation subset. All model/optimizer settings must match.
    varying = {"profile", "steps", "eval_questions", "eval_split"}
    checks.ensure({k: v for k, v in baseline.items() if k not in varying}
                  == {k: v for k, v in formal.items() if k not in varying}, "Formal recipe differs from the pilot")
    frozen = dict(training=formal, arms=list(checks.ARMS), training_recipe="original, without demonstration",
                  draw_count=8, seed=formal["seed"], primary_metric="paired E4 minus E0 strict pass@1, pooled20",
                  development_ids=[r["id"] for r in first + previous], pilot_design=file_sha256(pilot.ROOT / "design.json"),
                  sources={str(p): file_sha256(p) for p in read_json(pilot.PILOT / "identity.json")["files"]},
                  evaluator=file_sha256("src/evaluation/gsm8k_reproduction.py"))
    pilot.stable_file(DEV / "design.json", json.dumps(frozen, sort_keys=True, indent=2).encode())
    print("Original protocol | E0, E4 | 200 steps each | 20 development questions x 8 draws per policy", flush=True)
    if not run:
        return
    subprocess.run(training_command("prepare-model"), check=True)
    records = {r["id"]: r for r in checked_rows("rl", formal)}
    scores, training, responses = {}, {}, {}
    # Finish both subprocesses before this parent process allocates CUDA memory for generation.
    for arm in checks.ARMS:
        # The canonical driver verifies its run identity and resumes the standard checkpoint directory.
        subprocess.run(training_command("train", arm), check=True)
        status_path = FORMAL / arm / "status.json"
        status = read_json(status_path)
        checks.ensure(status["status"] == "completed" and status["steps"] == formal["steps"],
                      f"{arm} stopped at {status['steps']} steps ({status['status']}); see {status_path}")
        training[arm] = checks.audit.audit_training(FORMAL / arm, formal, arm, records)
    checks.ensure(training["E0"]["initial_adapter_digest"] == training["E4"]["initial_adapter_digest"],
                  "Different LoRA initializations")
    for arm in checks.ARMS:
        responses[arm] = []
        scores[arm] = {}
        for name, rows, cfg, cwd in (
            ("dev8", first, design["input_settings"]["original"], pilot.ROOT / "inputs/original"),
            ("dev12", previous, baseline, PROJECT_ROOT),
        ):
            out = DEV / name
            identity = dict(design=file_sha256(DEV / "design.json"), formal_identity=file_sha256(FORMAL / "identity.json"),
                            panel=name, prompt="original")
            pilot.stable_file(out / "identity.json", json.dumps(identity, sort_keys=True).encode())
            for rel in ("status.json", "adapter/adapter_config.json", "adapter/adapter_model.safetensors"):
                pilot.stable_file(out / arm / rel, (FORMAL / arm / rel).read_bytes())
            with chdir(cwd):
                evaluate(out, cfg, arm)
            part = checks.verified_eval(out, arm, rows, cfg, training[arm]["adapter_sha256"])
            scores[arm][name] = pass_metrics(part)
            responses[arm].extend(part)
        scores[arm]["pooled20"] = pass_metrics(responses[arm])
    effect = paired_delta(responses["E0"], responses["E4"], formal["seed"])
    dest = DEV / "results.json"
    write_json(dest, dict(training=training, evaluation=scores, pooled_E4_minus_E0=effect,
               scope="20 development questions, original training and evaluation prompts, single seed"))
    plot_mechanisms(FORMAL, DEV / "training.png", formal["reuse"])
    print(dest, flush=True)


if __name__ == "__main__":
    os.chdir(PROJECT_ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "run"])
    args = parser.parse_args()
    DEV.mkdir(parents=True, exist_ok=True)
    with FileLock(str(DEV / ".run.lock"), timeout=0):
        main(args.action == "run")
