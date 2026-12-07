"""Aggregate multi-answer RL probes without changing the training reward."""
from src.rewards.diagnostics import summarize_reward_groups


def probe_diagnostics(groups):
    converted=[]
    for g in groups:
        converted.append({'task_type':g['task_type'], 'difficulty':g.get('difficulty','unannotated'),
                          'samples':[{'diagnostics':c['diagnostics'], 'reward':c['verification']['reward'],
                                      'length':c['generated_token_count']} for c in g['completions']]})
    result=summarize_reward_groups(converted)
    sizes={len(g['completions']) for g in groups}
    result['sampled_pass_at_1']=result['strict_accuracy']
    result['pass_at_8']=sum(any(g['rewards']) for g in groups)/len(groups) if sizes=={8} else None
    result['pass_at_8_available']=sizes=={8}
    result['pass_at_8_scope']='RL diagnostic questions; n=k=8; no validation/test claim'
    return result
