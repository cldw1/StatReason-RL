"""Export optional small, independently verified reasoning-gym arithmetic data."""
import argparse
from pathlib import Path
import json

from _bootstrap import PROJECT_ROOT
from src.data.reasoning_gym_adapter import export_gym_release


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=PROJECT_ROOT / 'data/processed/reasoning-gym-round1')
    args = parser.parse_args()
    print(json.dumps(export_gym_release(args.output), ensure_ascii=False, indent=2))
