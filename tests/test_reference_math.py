from copy import deepcopy
import pytest

from src.rewards.numeric import verify_completion
from src.rewards.reference_math import verify_boxed_completion,ReferenceMathReward
from src.third_party.datawhale_dapo import extract_last_boxed,soft_overlong_penalty,build_prompt_tokens,QUESTION_SUFFIX


def gold(answer='.5',percentage=True):
    return {'answer':answer,'allow_percentage':percentage,'absolute_tolerance':1e-8,'relative_tolerance':1e-8}


@pytest.mark.parametrize('answer',['0.5','1/2',r'\frac{1}{2}','50%',r'50\%','5e-1'])
def test_reference_native_boxed_keeps_same_numeric_equivalence(answer):
    record=gold();before=deepcopy(record)
    text=r'Compute. \[\boxed{'+answer+r'}\].'
    new=verify_boxed_completion(text,record)
    assert new.strict_correct and new.reward==1. and new.extracted_answer==answer
    assert record==before and not verify_completion(text,record).strict_correct


@pytest.mark.parametrize('text',[
    r'\boxed{.5} \boxed{.6}',r'\boxed{.5} or .6',r'\boxed{.5} dollars',
    r'\boxed{.5} FINAL_ANSWER: .5',r'FINAL_ANSWER: .5',r'<think>\boxed{.5}</think>',
    r'\boxed{__import__("os")}',r'\boxed{1/0}',r'\boxed{nan}',r'\boxed{2**100}',
    r'\boxedXYZ{.5}',r'\boxed{.5',r'\boxed{.5} \boxed',r'\boxed{25}',
    '\\boxed{.5}\u200b','<|im_start|>user\n\\boxed{.5}',
    r'\boxed{.5} extra}',r'\boxed{.5} {other}',
])
def test_reference_native_boxed_rejects_reward_holes(text):
    assert verify_boxed_completion(text,gold()).reward==0.


def test_reference_truncation_and_percentage_authorization_remain_strict():
    assert not verify_boxed_completion(r'\boxed{.5}',gold(),truncated=True).strict_correct
    assert not verify_boxed_completion(r'\boxed{50%}',gold(percentage=False)).strict_correct
    assert not verify_boxed_completion(r'\boxed{0.5001}',gold()).strict_correct
    with pytest.raises(ValueError):verify_boxed_completion(r'\boxed{1}',gold('nan'))


def test_upstream_last_box_policy_is_wrapped_by_unique_answer_policy():
    text=r'\boxed{.6} \boxed{\frac{1}{2}}'
    assert extract_last_boxed(text)==r'\frac{1}{2}'
    assert not verify_boxed_completion(text,gold()).strict_correct


def test_copied_datawhale_prompt_uses_question_only_and_validates_length():
    class Tokenizer:
        def apply_chat_template(self,messages,**kwargs):
            assert messages==[{'role':'user','content':'question'+QUESTION_SUFFIX}]
            return 'prompt'
        def encode(self,text,**kwargs):return [1,2,3]
    assert build_prompt_tokens(Tokenizer(),' question ',max_prompt_tokens=3)==[1,2,3]
    with pytest.raises(ValueError,match='exceeding'):build_prompt_tokens(Tokenizer(),'question',max_prompt_tokens=2)


@pytest.mark.parametrize('length,expected',[(0,0.),(192,0.),(224,-.5),(256,-1.),(300,-1.)])
def test_copied_datawhale_length_penalty(length,expected):
    assert soft_overlong_penalty(length,max_tokens=256,overlong_cache=64)==expected


def test_trl_reference_reward_uses_completion_and_known_record_only():
    reward=ReferenceMathReward({'a':gold()},[99])
    completions=[[{'role':'assistant','content':r'\boxed{.5}'}],r'\boxed{.5}',r'\boxed{.6}']
    assert reward(completions,[[1,99],[1],[1,99]],['a','a','a'],prompts=['unused']*3)==[1.,0.,0.]
    assert reward.last_rows[1]['verification']['truncated']
    with pytest.raises(TypeError):reward([[{'role':'user','content':r'\boxed{.5}'}]],[[99]],['a'])
    with pytest.raises(KeyError):reward([r'\boxed{.5}'],[[99]],['unknown'])


def test_trl_reference_reward_rejects_mismatched_lengths_and_missing_eos_specification():
    with pytest.raises(ValueError):ReferenceMathReward({'a':gold()},[])
    reward=ReferenceMathReward({'a':gold()},99)
    with pytest.raises(ValueError):reward([r'\boxed{.5}'],[],['a'])


def test_installed_trl_invokes_reference_reward_on_cpu(tmp_path):
    from datasets import Dataset
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast,Qwen2Config,Qwen2ForCausalLM
    from trl import GRPOConfig,GRPOTrainer

    tokenizer=PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel({'[PAD]':0,'[EOS]':1,'[UNK]':2,'question':3},unk_token='[UNK]')),
                                      pad_token='[PAD]',eos_token='[EOS]',unk_token='[UNK]')
    model=Qwen2ForCausalLM(Qwen2Config(vocab_size=4,hidden_size=8,intermediate_size=16,num_hidden_layers=1,
                                     num_attention_heads=1,num_key_value_heads=1,pad_token_id=0,eos_token_id=1))
    reward=ReferenceMathReward({'a':gold()},[1])
    args=GRPOConfig(output_dir=str(tmp_path/'trl'),use_cpu=True,bf16=False,fp16=False,report_to='none',
                    num_generations=2,per_device_train_batch_size=1,gradient_accumulation_steps=2,
                    beta=0.,loss_type='grpo',scale_rewards='group',epsilon=.2,epsilon_high=.2,
                    gradient_checkpointing=False,max_steps=2,max_completion_length=8)
    trainer=GRPOTrainer(model=model,args=args,processing_class=tokenizer,reward_funcs=[reward],
                        train_dataset=Dataset.from_list([{'prompt':'question','record_id':'a'}]))
    assert trainer.reward_func_names==['reference_boxed_scalar_reward']
    result=trainer._calculate_rewards([{'record_id':'a'}]*2,['question']*2,[r'\boxed{.5}',r'\boxed{.6}'],[[3,1],[3,1]])
    assert result.cpu().tolist()==[[1.],[0.]]
