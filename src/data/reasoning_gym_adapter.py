"""Optional reasoning-gym scalar adapter; no upstream training code is copied.

Reference: open-thought/reasoning-gym, Apache-2.0, revision recorded below.
Keep its partial-credit score_answer separate from StatReason strict rewards.
"""
from __future__ import annotations

import ast
import hashlib
from importlib import metadata
from pathlib import Path
import random

from src.data.schema import canonical_json, question_key, validate_records
from src.rewards.numeric import parse_numeric
from src.utils.artifacts import file_sha256, write_json


UPSTREAM_REVISION = '5aea50d292a6427f12c63c77873ec8ae945cd2c0'


def checked_integer_expression(expression: str) -> int:
    """Independently recompute trusted generator arithmetic; never Python eval.

    The first adapter deliberately supports only integer +, -, *, parentheses.
    Model completions are never passed here. Divisions/exponents/calls fail.
    """
    if not isinstance(expression, str) or len(expression) > 512:
        raise ValueError('Invalid generator expression')
    root = ast.parse(expression.strip(), mode='eval')
    if sum(1 for _ in ast.walk(root)) > 128:
        raise ValueError('Expression is too complex')

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            value = node.value
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
            a, b = visit(node.left), visit(node.right)
            value = a + b if isinstance(node.op, ast.Add) else a - b if isinstance(node.op, ast.Sub) else a * b
        else:
            raise ValueError('Unsupported expression syntax')
        if abs(value) > 10**30:
            raise ValueError('Generated integer exceeds adapter bound')
        return value

    return visit(root.body)


def adapt_entries(entries: list[dict], *, rl_size: int, validation_size: int, seed: int,
                  blocked_questions=()) -> tuple[list[dict], dict]:
    """Deduplicate before splitting; no adjacent split seeds (seed+index overlap)."""
    if rl_size < 1 or validation_size < 1:
        raise ValueError('Both RL and validation sizes must be positive')
    blocked = {question_key(q) for q in blocked_questions}
    unique = {}
    dropped = 0
    for index, entry in enumerate(entries):
        expression = entry['metadata']['expression']
        value = checked_integer_expression(expression)
        if parse_numeric(str(entry['answer'])) != value:
            raise ValueError(f'Generator gold mismatch at entry {index}: {expression}')
        # Structural expression keys also catch question-style/spacing variants.
        key = ast.dump(ast.parse(expression.strip(), mode='eval'), include_attributes=False)
        if question_key(entry['question']) in blocked or key in unique:
            dropped += 1
            continue
        unique[key] = (index, entry, value)
    items = list(unique.values())
    random.Random(seed).shuffle(items)
    needed = rl_size + validation_size
    if len(items) < needed:
        raise ValueError(f'Need {needed} unique verified questions, found {len(items)}')
    records = []
    for position, (index, entry, value) in enumerate(items[:needed]):
        split = 'rl' if position < rl_size else 'validation'
        identity = {'revision': UPSTREAM_REVISION, 'seed': seed, 'index': index, 'entry': entry}
        record_id = 'gym-' + hashlib.sha256(canonical_json(identity).encode()).hexdigest()[:24]
        terms = entry['metadata']['num_terms']
        digits = entry['metadata']['num_digits']
        records.append({
            'id': record_id, 'source': 'reasoning-gym/basic_arithmetic',
            'task_type': 'basic_arithmetic', 'template_family': 'gym/basic_arithmetic',
            'question': entry['question'], 'parameters': entry['metadata'],
            'solution': f"{entry['metadata']['expression']} = {value}\nFINAL_ANSWER: {value}",
            'answer': str(value), 'answer_type': 'scalar', 'absolute_tolerance': 0,
            'relative_tolerance': 0, 'split': split, 'answer_unit': 'number',
            'allow_percentage': False, 'difficulty': f'terms={terms};digits={digits}',
            'provenance': identity,
        })
    audit = validate_records(records)
    audit.update(candidates=len(entries), dropped_duplicates_or_blocked=dropped,
                 independent_gold_check=True, upstream_partial_credit_used=False,
                 split_method='one_deduplicated_candidate_stream_then_seeded_shuffle',
                 template_ood_claimed=False)
    return records, audit


def export_gym_release(destination: Path, *, seed=20261118, rl_size=64, validation_size=16) -> dict:
    """Generate an optional small release; fail before mutation if dependency missing."""
    if destination.exists():
        raise FileExistsError('Use a new release directory; existing data is immutable')
    try:
        import reasoning_gym
    except ImportError as error:
        raise RuntimeError('Optional reasoning-gym is unavailable. See reports/opensource_round1/manual_handoff.md') from error
    settings = dict(seed=seed, size=8 * (rl_size + validation_size), min_terms=2, max_terms=4,
                    min_digits=1, max_digits=2, operators=['+', '-', '*'],
                    allow_parentheses=True, allow_negation=True)
    dataset = reasoning_gym.create_dataset('basic_arithmetic', **settings)
    entries = [dataset[i] for i in range(len(dataset))]
    records, audit = adapt_entries(entries, rl_size=rl_size, validation_size=validation_size, seed=seed)
    destination.mkdir(parents=True, exist_ok=False)
    (destination / 'original_entries.jsonl').write_text(
        ''.join(canonical_json(entry) + '\n' for entry in entries), encoding='utf-8')
    for split in ('rl', 'validation'):
        (destination / (split + '.jsonl')).write_text(
            ''.join(canonical_json(r) + '\n' for r in records if r['split'] == split), encoding='utf-8')
    manifest = {'reference_revision': UPSTREAM_REVISION, 'installed_version': metadata.version('reasoning-gym'),
                'settings': settings, 'statistics': audit,
                'upstream_version_may_differ_from_reference_revision': True,
                'original_entries_preserved': True,
                'file_sha256': {p.name: file_sha256(p) for p in destination.glob('*.jsonl')}}
    write_json(destination / 'manifest.json', manifest)
    return manifest
