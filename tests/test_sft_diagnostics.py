import math
import pytest
from src.evaluation.sft_diagnostics import token_roles,aggregate_token_losses


def test_teacher_force_roles_exclude_prompt_marker_and_classify_cross_boundary_token():
    text='FINAL_ANSWER: prompt\nbody\nFINAL_ANSWER: 3<eos>'
    begin=text.rfind('FINAL_ANSWER:');end=begin+len('FINAL_ANSWER:')
    offsets=[(0,12),(12,19),(19,begin),(begin-1,begin+5),(begin+5,end),(end,end+2),(end+2,len(text))]
    ids=[1,2,3,4,5,6,99];labels=[-100,-100,3,4,5,6,99]
    assert token_roles(ids,labels,offsets,text,99)==['masked','masked','body','marker','marker','answer','eos']


def test_token_loss_statistics_are_token_weighted_and_ignore_masked_nans():
    result=aggregate_token_losses([math.nan,1.,3.,8.],['masked','marker','marker','answer'])
    assert result['marker']['mean_nll']==2.
    assert result['all']['mean_nll']==4. and result['all']['tokens']==3
    with pytest.raises(ValueError,match='Invalid'):
        aggregate_token_losses([math.nan],['marker'])


def test_teacher_force_roles_reject_missing_reference_supervision():
    with pytest.raises(ValueError,match='No supervised'):
        token_roles([1],[-100],[(0,13)],'FINAL_ANSWER:',99)
    with pytest.raises(ValueError,match='Invalid causal'):
        token_roles([1],[1],[(0,13)],'FINAL_ANSWER:',99)
