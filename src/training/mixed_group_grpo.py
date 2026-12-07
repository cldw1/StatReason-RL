"""Reuse native TRL GRPO updates, generate independent groups sequentially."""
import torch
import torch.nn.functional as F
from trl import GRPOTrainer

from src.evaluation.storage import append_prediction
from src.rewards.reference_math_v2 import assess_boxed_completion_v2
from src.training.gsm8k_reproduction import GSMTrainer
from src.training.group_rewards import relative_advantages
from src.training.dapo_mechanisms import raw_group_status


class MixedReward:
    __name__ = "mixed_v1_symbolic"

    def __init__(self, records, eos, bridge):
        self.records, self.eos, self.bridge = records, eos, bridge
        self.samples = []

    def __call__(self, completions, completion_ids, record_id, **kwargs):
        self.samples = []
        for text, ids, key in zip(completions, completion_ids, record_id, strict=True):
            r = self.records[key]
            truncated = self.eos not in ids
            if r["domain"] == "gsm8k":
                score = assess_boxed_completion_v2(text, r, truncated=truncated)
                correct, reason = score.original.strict_correct, score.original.reason
                extra = dict(v1_correct=correct, v2_correct=score.relaxed.strict_correct,
                             format_valid=score.original.format_valid)
            else:
                result = self.bridge.check(r["gold_latex"], text, truncated)
                correct, reason = result["correct"], result["status"]
                extra = dict(symbolic=result)
            self.samples.append(dict(id=key, domain=r["domain"], completion=text, length=len(ids),
                                     truncated=truncated, correct=bool(correct), reason=reason,
                                     reward=float(correct), **extra))
        return [r["reward"] for r in self.samples]


def merge_group_outputs(parts, pad_id):
    """Left-pad prompts, right-pad completions/logprobs; conserve all valid tokens."""
    required = {"prompt_ids", "prompt_mask", "completion_ids", "completion_mask", "advantages", "num_items_in_batch"}
    allowed = required | {"old_per_token_logps", "ref_per_token_logps"}
    if not parts or not required <= parts[0].keys() or any(set(p) != set(parts[0]) for p in parts) or set(parts[0]) - allowed:
        raise ValueError("Unexpected native TRL output keys")
    merged = {}
    for k in parts[0]:
        values = [p[k] for p in parts]
        if k == "num_items_in_batch":
            merged[k] = sum(values)
        elif k == "advantages":
            merged[k] = torch.cat(values, dim=0)
        else:
            if any(v.ndim != 2 for v in values):
                raise ValueError(f"Unexpected tensor shape: {k}")
            width = max(v.shape[1] for v in values)
            left = k.startswith("prompt_")
            value = pad_id if k.endswith("_ids") else 0
            merged[k] = torch.cat([F.pad(v, (width-v.shape[1],0) if left else (0,width-v.shape[1]), value=value)
                                   for v in values], dim=0)
    if int(merged["completion_mask"].sum()) != int(merged["num_items_in_batch"]):
        raise ValueError("Merged token normalizer changed")
    return merged


class MixedGroupTrainer(GSMTrainer):
    """Six independent G=4 groups per rollout; each generation call stays G=4."""
    def _generate_and_score_completions(self, inputs):
        g, n = self.settings["group_size"], self.settings["questions_per_rollout"]
        if len(inputs) != g * n:
            raise ValueError(f"Expected {g*n} generation samples, got {len(inputs)}")
        pieces = [inputs[i:i+g] for i in range(0, len(inputs), g)]
        keys = [p[0]["record_id"] for p in pieces]
        if len(set(keys)) != n or any({v["record_id"] for v in p} != {k} for p,k in zip(pieces,keys,strict=True)):
            raise ValueError("Native sampler did not preserve independent groups")
        outputs, logs = [], []
        for group, key in zip(pieces, keys, strict=True):
            output = GRPOTrainer._generate_and_score_completions(self, group)
            samples = list(self.scorer.samples)
            raw = [s["reward"] for s in samples]
            torch.testing.assert_close(output["advantages"].float().cpu(),
                torch.tensor(relative_advantages(raw)["advantages"]), atol=1e-5, rtol=1e-5)
            mask = output["completion_mask"].bool()
            if int(mask.sum()) != sum(s["length"] for s in samples) or int(output["num_items_in_batch"]) != int(mask.sum()):
                raise ValueError("Native group token normalizer mismatch")
            if self.state.global_step == 0:
                torch.testing.assert_close(output["ref_per_token_logps"][mask], output["old_per_token_logps"][mask],
                                           atol=1e-6, rtol=1e-6)
            outputs.append(output)
            logs.append(dict(id=key, domain=samples[0]["domain"], **raw_group_status(raw), samples=samples,
                             generated_tokens=int(mask.sum()), advantages=output["advantages"].float().cpu().tolist()))
        merged = merge_group_outputs(outputs, self.processing_class.pad_token_id)
        append_prediction(self.session / "multi_groups.jsonl", dict(step=self.state.global_step, groups=logs,
                         questions=len(logs), generated_tokens=int(merged["num_items_in_batch"])))
        return merged
