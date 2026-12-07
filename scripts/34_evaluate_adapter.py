"""Evaluate an RL/SFT adapter on the configured development panel."""
from _bootstrap import PROJECT_ROOT
from src.evaluation.runner import run_cli

if __name__=='__main__':
    raise SystemExit(run_cli(PROJECT_ROOT,run_type='adapter_development',allow_adapter=True))
