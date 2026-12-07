"""Validate the audited TRL implementation before loading model weights.

Source: huggingface/trl v0.23.1, Apache-2.0. This module checks the installed
dependency; it does not vendor or replace the upstream policy objective.
"""
from __future__ import annotations

import hashlib
from importlib import metadata
import inspect
from pathlib import Path


AUDITED_VERSION = '0.23.1'
OFFICIAL_BLOBS = {
    'grpo_config.py': 'b516b85840c02b64078526af89e31086e22bc921',
    'grpo_trainer.py': '7c4e5d265bec323f7e8e1eb1657ae450fb4f5e4b',
}
EXPLICIT_FIELDS = ('loss_type', 'scale_rewards', 'epsilon', 'epsilon_high',
                   'beta', 'importance_sampling_level', 'mask_truncated_completions')


def git_blob_sha(text: str) -> str:
    payload = text.replace('\r\n', '\n').encode('utf-8')
    return hashlib.sha1(b'blob ' + str(len(payload)).encode() + b'\0' + payload).hexdigest()


def check_trl_compatibility(settings: dict) -> dict:
    """Reject silent default changes or locally patched trainer implementations."""
    version = metadata.version('trl')
    if version != AUDITED_VERSION:
        raise RuntimeError(f'Expected audited TRL {AUDITED_VERSION}, installed {version}; use the pinned environment.')
    from trl import GRPOConfig, GRPOTrainer

    missing = set(EXPLICIT_FIELDS) - settings.keys()
    if missing:
        raise ValueError(f'GRPO/DAPO semantics must be explicit: {sorted(missing)}')
    if settings['loss_type'] not in ('grpo', 'dapo') or settings['scale_rewards'] != 'group':
        raise ValueError('Only audited grpo/dapo loss with group reward scaling is supported')
    if settings['importance_sampling_level'] != 'token':
        raise ValueError('Only token importance ratios have been audited')
    # The audit code keeps per-token reference/old probabilities for all samples.
    if settings['mask_truncated_completions']:
        raise ValueError('Truncation loss masking needs a separate audit protocol')
    files = {}
    for cls in (GRPOConfig, GRPOTrainer):
        path = Path(inspect.getfile(cls))
        blob = git_blob_sha(path.read_text(encoding='utf-8'))
        if blob != OFFICIAL_BLOBS[path.name]:
            raise RuntimeError(f'Installed {path.name} differs from official TRL {AUDITED_VERSION}')
        files[path.name] = {'git_blob_sha': blob, 'matches_official': True}
    return {'version': version, 'official_sources': files,
            'explicit_settings': {k: settings[k] for k in EXPLICIT_FIELDS},
            'upstream_defaults': {k: GRPOConfig.__dataclass_fields__[k].default for k in EXPLICIT_FIELDS},
            'default_loss_is_not_vanilla_grpo': True}
