"""Multi-question DAPO combination with an explicit generated-token budget."""
import torch
from trl import GRPOTrainer

from src.evaluation.storage import append_prediction
from src.third_party.datawhale_dapo import soft_overlong_penalty
from src.training.dapo_mechanisms import DynamicSamplingBudgetExhausted, raw_group_status
from src.training.group_rewards import relative_advantages
from src.training.mixed_group_grpo import MixedReward, MixedGroupTrainer, merge_group_outputs


class ShapedMixedReward(MixedReward):
    __name__ = "mixed_v1_symbolic_overlong"

    def __init__(self, records, eos, bridge, maximum=1024, buffer=128):
        super().__init__(records, eos, bridge)
        self.maximum, self.buffer = maximum, buffer

    def __call__(self, completions, completion_ids, record_id, **kwargs):
        super().__call__(completions, completion_ids, record_id, **kwargs)
        for row in self.samples:
            row["raw_reward"] = float(row["correct"])
            row["penalty"] = soft_overlong_penalty(row["length"], max_tokens=self.maximum, overlong_cache=self.buffer)
            row["reward"] = row["raw_reward"] + row["penalty"]
        return [r["reward"] for r in self.samples]


class ComputeBudget:
    def __init__(self, limit, spent=0):
        if not 0 <= spent <= limit:
            raise ValueError("Invalid existing token spend")
        self.limit, self.spent = int(limit), int(spent)

    def reserve(self, capacity):
        if self.spent + capacity > self.limit:
            raise DynamicSamplingBudgetExhausted("token_budget")

    def record(self, tokens, capacity):
        if not 0 < tokens <= capacity or self.spent + tokens > self.limit:
            raise ValueError("Candidate token budget mismatch")
        self.spent += tokens


class MixedDAPOTrainer(MixedGroupTrainer):
    """Reject uniform raw correctness; only complete six-group batches update."""
    def __init__(self, *, alternatives, budget, **kwargs):
        self.alternatives, self.budget = alternatives, budget
        super().__init__(**kwargs)

    def _generate_and_score_completions(self, inputs):
        g, n = self.settings["group_size"], self.settings["questions_per_rollout"]
        if len(inputs) != g*n:
            raise ValueError("Unexpected DAPO generation batch")
        pieces = [inputs[i:i+g] for i in range(0,len(inputs),g)]
        keys = [p[0]["record_id"] for p in pieces]
        if len(set(keys)) != n or any({v["record_id"] for v in p} != {k} for p,k in zip(pieces,keys,strict=True)):
            raise ValueError("Unexpected scheduled group order")
        outputs, accepted = [], []
        capacity = g*self.settings["max_tokens"]
        for slot, (group,key) in enumerate(zip(pieces,keys,strict=True)):
            for attempt, candidate in enumerate([group[0],*self.alternatives[key]],1):
                self.budget.reserve(capacity)
                output = GRPOTrainer._generate_and_score_completions(self,[candidate]*g)
                samples = list(self.scorer.samples)
                if len(samples)!=g or any(s["id"]!=candidate["record_id"] for s in samples):
                    raise ValueError("Reward scorer lost candidate identity")
                raw = [s["raw_reward"] for s in samples]
                shaped = [s["reward"] for s in samples]
                group_status=raw_group_status(raw)
                torch.testing.assert_close(output["advantages"].float().cpu(),
                    torch.tensor(relative_advantages(shaped)["advantages"]),atol=1e-5,rtol=1e-5)
                mask=output["completion_mask"].bool();tokens=int(mask.sum())
                if tokens!=sum(s["length"] for s in samples) or tokens!=int(output["num_items_in_batch"]):
                    raise ValueError("Native candidate token normalizer mismatch")
                if self.state.global_step==0:
                    torch.testing.assert_close(output["ref_per_token_logps"][mask],output["old_per_token_logps"][mask],atol=1e-6,rtol=1e-6)
                self.budget.record(tokens,capacity)
                log=dict(step=self.state.global_step,slot=slot,initial_id=key,id=candidate["record_id"],domain=samples[0]["domain"],
                         attempt=attempt,accepted=group_status["mixed"],**group_status,samples=samples,generated_tokens=tokens,
                         advantages=output["advantages"].float().cpu().tolist(),cumulative_generated_tokens=self.budget.spent)
                append_prediction(self.session/"candidates.jsonl",log)
                if group_status["mixed"]:
                    outputs.append(output);accepted.append(log);break
            else:
                raise DynamicSamplingBudgetExhausted("attempt_limit")
        merged=merge_group_outputs(outputs,self.processing_class.pad_token_id)
        if len({r["id"] for r in accepted})!=n:
            raise ValueError("Duplicate accepted prompt within rollout")
        append_prediction(self.session/"multi_groups.jsonl",dict(step=self.state.global_step,questions=n,groups=accepted,
                    generated_tokens=int(merged["num_items_in_batch"]),cumulative_generated_tokens=self.budget.spent))
        return merged
