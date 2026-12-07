"""Run from the project on Windows or Linux. One process/GPU, resumable per arm."""
import argparse
import json
import os
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

from _bootstrap import PROJECT_ROOT
from filelock import FileLock

from src.training.gsm8k_reproduction import ARMS, checked_rows, read_settings, snapshot, train_arm
from src.utils.artifacts import file_sha256, write_json


def prepare_model(settings):
    """Let the Hub resume its partial file; retry transient HTTP transfer failures only."""
    from requests.exceptions import ChunkedEncodingError, ConnectionError, Timeout
    for attempt in range(1, 4):
        try:
            path = snapshot(settings)
            break
        except (ChunkedEncodingError, ConnectionError, Timeout) as error:
            if attempt == 3:
                raise SystemExit(f"Model download interrupted ({type(error).__name__}). "
                                 "Existing cache retained. Rerun this command after connectivity returns.") from None
            print(f"Model transfer interrupted ({type(error).__name__}). Retrying with the existing cache "
                  f"({attempt + 1}/3).", flush=True)
            time.sleep(2 * attempt)
    # Published SHA-256 of model.safetensors at this specific Qwen revision.
    if (settings["model"], settings["revision"]) == ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"):
        digest = file_sha256(path / "model.safetensors")
        if digest != "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee":
            raise SystemExit(f"Weight SHA-256 mismatch at {path}. Local files retained. Training has not started.")
        print("Model SHA-256 OK.", flush=True)
    print(f"Model ready: {path}", flush=True)


def main():
    os.chdir(PROJECT_ROOT)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["plan", "prepare-model", "train", "evaluate", "report", "all"])
    cli.add_argument("--profile", choices=["smoke", "pilot", "formal"], default="formal")
    cli.add_argument("--arm", choices=["Base", *ARMS])
    cli.add_argument("--output", type=Path, default=Path("outputs/gsm8k_reproduction"))
    args = cli.parse_args()
    s = read_settings(args.profile)
    out = args.output / args.profile
    if version("trl") != "0.23.1":
        raise RuntimeError("This recipe is verified against trl==0.23.1")
    if args.action == "plan":
        print(json.dumps(dict(settings=s, training_examples=len(checked_rows("rl", s)), arms=ARMS), indent=2))
        return
    if args.action == "prepare-model":
        prepare_model(s)
        return
    if args.action == "all" or (args.arm is None and args.action in ("train", "evaluate")):
        if args.profile != "smoke":
            prepare_model(s)
        def invoke(action, arm):
            cmd = [sys.executable, __file__, action, "--profile", args.profile, "--output", str(args.output)]
            if arm:
                cmd.extend(["--arm", arm])
            subprocess.run(cmd, check=True)
        if args.action != "evaluate":
            for arm in ([args.arm] if args.arm else ARMS):
                if arm != "Base":
                    invoke("train", arm)
        if args.action != "train":
            for arm in (list(dict.fromkeys(["Base", args.arm])) if args.arm else ["Base", *ARMS]):
                invoke("evaluate", arm)
            invoke("report", None)
        return
    out.mkdir(exist_ok=True, parents=True)
    with FileLock(str(out / ".run.lock"), timeout=0):
        sources = ["src/training/gsm8k_reproduction.py", "src/training/dapo_mechanisms.py",
                   "src/training/group_rewards.py", "src/rewards/reference_math.py", "src/rewards/numeric.py",
                   "src/evaluation/answer_diagnostics.py", "src/evaluation/answer_diagnostics_v2.py",
                   "src/third_party/datawhale_dapo.py", "src/models/lora.py"]
        identity = dict(settings=s, files={p: file_sha256(p) for p in sources},
                        versions={k: version(k) for k in ("torch", "transformers", "trl", "peft", "accelerate", "datasets")})
        manifest = out / "identity.json"
        if manifest.exists() and json.loads(manifest.read_text()) != identity:
            raise ValueError("Experiment identity changed. Keep the old run and select a new --output.")
        if not manifest.exists():
            write_json(manifest, identity)
        if args.action == "report":
            from src.evaluation.gsm8k_reproduction import report
            report(out, s)
        elif args.action == "evaluate":
            from src.evaluation.gsm8k_reproduction import evaluate
            evaluate(out, s, args.arm)
        elif args.arm == "Base":
            cli.error("Base is only for evaluation")
        else:
            train_arm(out, s, args.arm, snapshot(s))


if __name__ == "__main__":
    main()
