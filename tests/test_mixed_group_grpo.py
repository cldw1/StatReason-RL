import torch

from src.training.mixed_group_grpo import merge_group_outputs, MixedReward


def part(prompt, completion, advantages):
    return dict(prompt_ids=torch.tensor([prompt]), prompt_mask=torch.ones(1,len(prompt),dtype=torch.long),
                completion_ids=torch.tensor([completion]), completion_mask=torch.ones(1,len(completion),dtype=torch.long),
                advantages=torch.tensor([advantages]), old_per_token_logps=torch.ones(1,len(completion)),
                ref_per_token_logps=torch.ones(1,len(completion)), num_items_in_batch=torch.tensor(len(completion)))


def test_merge_preserves_masks_advantages_and_global_token_denominator():
    merged=merge_group_outputs([part([1,2],[3,4,5],1.),part([6],[7,8],-1.)],0)
    assert merged["prompt_ids"].tolist()==[[1,2],[0,6]]
    assert merged["prompt_mask"].tolist()==[[1,1],[0,1]]
    assert merged["completion_ids"].tolist()==[[3,4,5],[7,8,0]]
    assert merged["completion_mask"].tolist()==[[1,1,1],[1,1,0]]
    assert merged["ref_per_token_logps"].tolist()==[[1.,1.,1.],[1.,1.,0.]]
    assert merged["advantages"].tolist()==[1.,-1.]
    assert int(merged["num_items_in_batch"])==5


def test_mixed_reward_source_routing_and_truncated_flag():
    class Bridge:
        def check(self,gold,completion,truncated):
            assert gold==r"\sqrt{2}" and not truncated
            return dict(correct=True,status="correct")
    records={"g":dict(domain="gsm8k",question="How many dollars?",answer="10",absolute_tolerance=0,relative_tolerance=0),
             "m":dict(domain="math",gold_latex=r"\sqrt{2}")}
    scorer=MixedReward(records,99,Bridge())
    assert scorer([r"\boxed{10} dollars",r"\boxed{\sqrt{2}}",r"\boxed{10}"],[[99],[99],[1]],["g","m","g"])==[0.,1.,0.]
    assert scorer.samples[0]["v2_correct"] and not scorer.samples[0]["v1_correct"]
