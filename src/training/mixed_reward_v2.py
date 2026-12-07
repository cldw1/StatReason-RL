"""Match the GSM8K training reward to the frozen V2 evaluation protocol."""
from src.training.mixed_group_grpo import MixedReward


class MixedRewardV2(MixedReward):
    __name__ = "mixed_v2_symbolic"

    def __call__(self, completions, completion_ids, record_id, **kwargs):
        super().__call__(completions, completion_ids, record_id, **kwargs)
        for sample in self.samples:
            if sample["domain"] == "gsm8k":
                sample["v1_reason"] = sample["reason"]
                sample["correct"] = sample["v2_correct"]
                sample["reward"] = float(sample["correct"])
                if sample["v2_correct"] and not sample["v1_correct"]:
                    sample["reason"] = "v2_terminal_unit_correct"
        return [s["reward"] for s in self.samples]
