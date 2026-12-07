"""Versioned native-boxed protocol; old FINAL_ANSWER scores are never rewritten."""
from dataclasses import replace
import re
import unicodedata

from src.evaluation.answer_diagnostics import _latex_scalar
from src.evaluation.answer_diagnostics_v2 import ALLOWED_ENDINGS
from src.rewards.numeric import Verification,MAX_COMPLETION_CHARS,verify_completion,NumericParseError,completion_text
from src.third_party.datawhale_dapo import extract_last_boxed

PROTOCOL='datawhale_boxed_scalar_v1'


def verify_boxed_completion(completion:str,record:dict,*,truncated=False)->Verification:
    """Upstream extraction + local unique terminal scalar and tolerance safeguards.

    This is a new declared answer protocol, never a fallback added to the old
    strict judge. It rejects FINAL_ANSWER and mixed/multiple final declarations.
    No symbolic evaluation, last-number search, partial credit or tolerance change.
    """
    baseline=verify_completion('',record,truncated=truncated)  # also validate gold/tolerances
    if not isinstance(completion,str):raise TypeError('completion must be generated text')
    markers=list(re.finditer(r'\\boxed',completion))
    count=len(markers)
    failure=None
    if len(completion)>MAX_COMPLETION_CHARS:failure='completion_too_long'
    elif any(unicodedata.category(c) in ('Cc','Cf') and c not in '\n\r\t' for c in completion):failure='forbidden_control_character'
    elif re.search(r'FINAL_ANSWER|</?think>|<\|(?:im_start|im_end)\|>',completion,re.I):failure='mixed_protocol_or_thinking'
    elif count!=1:failure='multiple_boxed_answers' if count else 'missing_boxed_answer'
    elif not re.match(r'\\boxed\s*\{',completion[markers[0].start():]):failure='invalid_boxed_syntax'
    raw=extract_last_boxed(completion) if failure is None else None
    if failure is None:
        opening=completion.index('{',markers[0].start());depth=1;end=opening+1
        while end<len(completion) and depth:
            if completion[end]=='{':depth+=1
            elif completion[end]=='}':depth-=1
            end+=1
        if raw is None or depth or completion[end:].strip() not in ALLOWED_ENDINGS:
            failure='nonterminal_or_incomplete_boxed_answer'
    if failure is not None:
        return replace(baseline,marker_count=count,reason='truncated_completion' if truncated else failure)
    try:
        scalar=_latex_scalar(raw)
    except NumericParseError as error:
        return replace(baseline,marker_count=count,structure_valid=True,extracted_answer=raw,
                       reason='truncated_completion' if truncated else str(error))
    verified=verify_completion('FINAL_ANSWER: '+scalar,record,truncated=truncated)
    return replace(verified,marker_count=count,extracted_answer=raw)


class ReferenceMathReward:
    """TRL 0.23.1 custom reward interface; does not implement an optimizer/loss."""
    __name__='reference_boxed_scalar_reward'

    def __init__(self,records,eos_ids):
        self.records=records
        self.eos_ids={eos_ids} if isinstance(eos_ids,int) else set(eos_ids)
        if not self.eos_ids:raise ValueError('EOS IDs required for truncation checks')
        self.last_rows=[]

    def __call__(self,completions,completion_ids,record_id,**kwargs):
        rows=[]
        for completion,ids,key in zip(completions,completion_ids,record_id,strict=True):
            text=completion_text(completion)
            verdict=verify_boxed_completion(text,self.records[key],truncated=not any(int(t) in self.eos_ids for t in ids))
            rows.append({'id':key,'completion':text,'verification':verdict.to_dict(),'reward':verdict.reward,
                         'answer_protocol':PROTOCOL})
        self.last_rows=rows
        return [r['reward'] for r in rows]
