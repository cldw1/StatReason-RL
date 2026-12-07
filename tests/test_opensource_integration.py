"""Boundary checks and mathematical regressions for the optional integration."""
from copy import deepcopy
from pathlib import Path

import pytest

from src.data.reasoning_gym_adapter import adapt_entries, checked_integer_expression
from src.rewards.diagnostics import diagnose_completion, summarize_reward_groups
from src.training.grpo_trainer import AuditedGRPOTrainer
from src.training.trl_compat import check_trl_compatibility
from src.utils.config import load_config


ROOT = Path(__file__).resolve().parents[1]
RECORD = dict(answer='0.25', absolute_tolerance=0, relative_tolerance=0,
              allow_percentage=True, task_type='conditional_probability')


@pytest.mark.parametrize('text', ['FINAL_ANSWER: 1/4', 'FINAL_ANSWER: 25%', 'FINAL_ANSWER: 2.5e-1'])
def test_exact_equivalent_scalars_keep_strict_reward(text):
    result = diagnose_completion(text, RECORD, truncated=False)
    assert result['training_reward'] == 1 and result['numeric_correct']


def test_unique_terminal_box_is_diagnostic_not_training_credit():
    result = diagnose_completion(r'Thus $\boxed{\frac{1}{4}}$.', RECORD, truncated=False)
    assert result['numeric_correct'] and result['training_reward'] == 0
    for text in [r'\boxed{0.25} then \boxed{0.5}', 'FINAL_ANSWER: 0.25\nFINAL_ANSWER: 0.5',
                 'We used 0.25 and 0.5 in the calculation']:
        result = diagnose_completion(text, RECORD, truncated=False)
        assert not result['numeric_correct'] and result['training_reward'] == 0


def test_truncated_answer_does_not_receive_strict_or_numeric_accuracy_credit():
    result = diagnose_completion('FINAL_ANSWER: 0.25', RECORD, truncated=True)
    assert result['candidate_correct_ignoring_truncation']
    assert not result['numeric_correct'] and result['training_reward'] == 0


def test_shaping_does_not_disguise_zero_correctness_variance():
    samples = [dict(diagnostics=diagnose_completion('FINAL_ANSWER: 0', RECORD, truncated=False),
                    reward=r, length=n) for r, n in [(0., 10), (-.5, 112)]]
    result = summarize_reward_groups([dict(task_type='bayes', difficulty='easy', samples=samples)])
    assert result['raw_zero_variance_group_rate'] == 1
    assert result['raw_effective_group_rate'] == 0 and result['shaped_effective_group_rate'] == 1
    assert result['generated_tokens'] == 122
    assert result['by_difficulty']['easy']['completions'] == 2


def test_trl_callback_accepts_only_completion_messages_and_keeps_gold_boundary():
    trainer = object.__new__(AuditedGRPOTrainer)
    trainer.eos_token_id = 2
    trainer.audit_records = {'x': RECORD}
    assert trainer.strict_numeric_reward([[dict(role='assistant', content='FINAL_ANSWER: 0.25')]],
                                          [[1, 2]], ['x']) == [1.]
    with pytest.raises(TypeError):
        trainer.strict_numeric_reward([[dict(role='user', content='FINAL_ANSWER: 0.25')]], [[1, 2]], ['x'])


def test_installed_trl_is_official_and_explicit_semantics_are_required(monkeypatch):
    settings = load_config(ROOT / 'configs/integration_round1/E0_smoke.yaml')['trainer']
    audit = check_trl_compatibility(settings)
    assert audit['default_loss_is_not_vanilla_grpo']
    assert audit['upstream_defaults']['loss_type'] == 'dapo'
    invalid = deepcopy(settings)
    del invalid['loss_type']
    with pytest.raises(ValueError, match='explicit'):
        check_trl_compatibility(invalid)
    monkeypatch.setattr('src.training.trl_compat.metadata.version', lambda name: '1.0.0')
    with pytest.raises(RuntimeError, match='Expected audited'):
        check_trl_compatibility(settings)


def test_explicit_generation_kwargs_block_checkpoint_top_p_fallback():
    from transformers import GenerationConfig, Qwen3Config, Qwen3ForCausalLM
    model = Qwen3ForCausalLM(Qwen3Config(vocab_size=32, hidden_size=16,
                                       intermediate_size=32, num_hidden_layers=1,
                                       num_attention_heads=2, num_key_value_heads=1, head_dim=8))
    model.generation_config = GenerationConfig(do_sample=True, top_p=.95, top_k=20,
                                               transformers_version='4.51.0')
    protocol = GenerationConfig(do_sample=True, top_p=1., top_k=0)
    fallback, _ = model._prepare_generation_config(protocol)
    explicit, _ = model._prepare_generation_config(protocol, do_sample=True, top_p=1., top_k=0)
    assert fallback.top_p == .95
    assert explicit.top_p == 1. and explicit.top_k == 0


@pytest.mark.parametrize('expression', ['__import__("os")', '2**1000', '3/2', 'True', '[1]', '10**999999'])
def test_generated_gold_validator_rejects_unsupported_syntax(expression):
    with pytest.raises(ValueError):
        checked_integer_expression(expression)


def gym_entry(expression, answer, question=None):
    return dict(question=question or f'Calculate {expression}.', answer=str(answer),
                metadata=dict(expression=expression, num_terms=3, num_digits=1))


def test_independent_gold_detects_precedence_mismatch_before_release():
    with pytest.raises(ValueError, match='gold mismatch'):
        adapt_entries([gym_entry('2 + 3 * 4', 20)], rl_size=1, validation_size=1, seed=7)
    assert checked_integer_expression('2 + 3 * 4') == 14


def test_gym_split_deduplicates_expressions_and_is_seed_reproducible():
    entries = [gym_entry('2+3', 5), gym_entry('2 + 3', 5, 'What is 2+3?'),
               gym_entry('3*4', 12), gym_entry('8-1', 7), gym_entry('(1+2)*3', 9)]
    a, audit = adapt_entries(entries, rl_size=2, validation_size=2, seed=9)
    b, _ = adapt_entries(entries, rl_size=2, validation_size=2, seed=9)
    assert a == b and audit['dropped_duplicates_or_blocked'] == 1
    assert len({r['parameters']['expression'].replace(' ', '') for r in a}) == 4
    assert {r['split'] for r in a} == {'rl', 'validation'}
    assert all(r['absolute_tolerance'] == r['relative_tolerance'] == 0 for r in a)


def test_gym_export_keeps_original_entries_and_refuses_overwrite(monkeypatch, tmp_path):
    import sys
    from types import SimpleNamespace
    from src.data.reasoning_gym_adapter import export_gym_release
    from src.data.storage import read_jsonl
    entries = [gym_entry(f'{n}+1', n+1) for n in range(8)]
    monkeypatch.setitem(sys.modules, 'reasoning_gym', SimpleNamespace(create_dataset=lambda *a, **kw:entries))
    monkeypatch.setattr('src.data.reasoning_gym_adapter.metadata.version', lambda name:'fixture_not_installed_package')
    target = tmp_path/'release'
    manifest = export_gym_release(target, rl_size=2, validation_size=2)
    assert read_jsonl(target/'original_entries.jsonl') == entries
    assert len(read_jsonl(target/'rl.jsonl')) == len(read_jsonl(target/'validation.jsonl')) == 2
    assert manifest['statistics']['independent_gold_check']
    with pytest.raises(FileExistsError):
        export_gym_release(target)


def test_pass_at_8_requires_eight_real_samples_in_each_group():
    from src.evaluation.reward_probe import probe_diagnostics
    correct = diagnose_completion('FINAL_ANSWER: 0.25', RECORD, truncated=False)
    wrong = diagnose_completion('FINAL_ANSWER: 0.5', RECORD, truncated=False)
    samples=[dict(diagnostics=d, verification=d['strict'], generated_token_count=4)
             for d in [correct]+[wrong]*7]
    group=dict(task_type='bayes', rewards=[1.]+[0.]*7, completions=samples)
    result=probe_diagnostics([group])
    assert result['sampled_pass_at_1'] == .125 and result['pass_at_8'] == 1.
    group['completions']=samples[:4]
    group['rewards']=group['rewards'][:4]
    assert probe_diagnostics([group])['pass_at_8'] is None


def test_additional_release_hash_and_split_leakage_are_checked(tmp_path):
    import json
    from src.data.schema import canonical_json
    from src.training.rl_data import prepare_rl_data
    from src.utils.artifacts import file_sha256, write_json
    root=tmp_path/'original'

    def record(key, source, split='rl'):
        return dict(id=key, source=source, split=split, task_type='arithmetic', template_family=key,
                    question=key+'?', parameters=dict(n=key), solution='computed', answer='5',
                    answer_type='scalar', absolute_tolerance=0, relative_tolerance=0,
                    answer_unit='number', allow_percentage=False)

    def release(path, rows):
        path.mkdir(parents=True,exist_ok=True)
        files={}
        for split in {r['split'] for r in rows}:
            target=path/(split+'.jsonl')
            target.write_text(''.join(canonical_json(r)+'\n' for r in rows if r['split']==split),encoding='utf-8')
            files[target.name]=file_sha256(target)
        write_json(path/'manifest.json',dict(file_sha256=files))

    release(root/'statistics_full',[record('s','statreason_synthetic'),
                                    record('original-val','statreason_synthetic','validation')])
    release(root/'gsm8k',[record('g','openai/gsm8k')])
    extra=tmp_path/'extra'
    rows=[record('e','reasoning-gym/basic_arithmetic'),record('v','reasoning-gym/basic_arithmetic','validation')]
    release(extra,rows)
    from types import SimpleNamespace
    tokenizer=SimpleNamespace(apply_chat_template=lambda messages,**kw:str(messages),encode=lambda text,**kw:[1]*len(text))
    settings=dict(max_train_examples=3,smoke_task_priority=['arithmetic'],selection_note='fixture',
                  additional_releases=[dict(path=str(extra),source='reasoning-gym/basic_arithmetic')])
    _,records,selection=prepare_rl_data(tokenizer,root,settings,4096,42)
    assert len(records)==3 and selection['selected_by_source']['reasoning-gym/basic_arithmetic']==1
    with (extra/'rl.jsonl').open('a',encoding='utf-8') as stream:
        stream.write('\n')
    with pytest.raises(ValueError,match='hash mismatch'):
        prepare_rl_data(tokenizer,root,settings,4096,42)
    rows[0]['question']='original-val?'
    release(extra,rows)
    with pytest.raises(ValueError,match='跨 split'):
        prepare_rl_data(tokenizer,root,settings,4096,42)
