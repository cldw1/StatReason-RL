# Third-party sources and project contributions

StatReason-RL uses the installed **Hugging Face TRL 0.23.1**, **Transformers 4.57.1** and **PEFT 0.17.1** packages for model/LoRA infrastructure, training, the GRPO/DAPO policy objective, optimization and serialization. These upstream libraries are distributed under Apache-2.0; their bundled licenses and notices remain with the packages. This project does not claim their trainer implementations as original work.

Source versions and reviewed file blob hashes are in [source_manifest.json](reports/opensource_round1/source_manifest.json).

| Source | License reviewed | Use in this round |
|---|---|---|
| [huggingface/trl](https://github.com/huggingface/trl/tree/v0.23.1) | [Apache-2.0](https://github.com/huggingface/trl/blob/v0.23.1/LICENSE) | Runtime dependency and official source/API checks; inherited policy objective |
| [vukrosic/reasoning-rl](https://github.com/vukrosic/reasoning-rl/tree/1296e10a7b40d4de82565504a6cca025bb93d33e) | No root LICENSE found at the reviewed revision | Reference for raw-completion probes, format mismatch and truncation diagnosis; no source copied |
| [datawhalechina/agentic-rl-lab](https://github.com/datawhalechina/agentic-rl-lab/tree/75fbe27f94593501bff5dbd4dd99998fc8e4d3b1) | [Apache-2.0](THIRD_PARTY_LICENSES/datawhale-agentic-rl-lab.txt) | Directly extract prompt construction, boxed extraction, soft overlong penalty and question suffix into src/third_party/datawhale_dapo.py; compare four DAPO mechanisms; no PyTRIO backend used |
| [open-thought/reasoning-gym](https://github.com/open-thought/reasoning-gym/tree/5aea50d292a6427f12c63c77873ec8ae945cd2c0) | [Apache-2.0](https://github.com/open-thought/reasoning-gym/blob/5aea50d292a6427f12c63c77873ec8ae945cd2c0/LICENSE) | Optional public generation API adapter; independently rechecked scalar gold and own strict rewards; actual package execution pending |

The project-specific work includes probability/statistics generation, strict numeric verification, immutable split/config/model identities, a frozen SFT reference, bounded online dynamic sampling, length shaping, independent loss checks, live and offline diagnostics, controlled comparisons and paired statistical analysis. The limited single-GPU adaptation keeps KL fixed and is described as **DAPO-style**, not a reproduction of the original paper's full training scale or results.

No upstream experiment numbers, plots or training logs are presented as StatReason-RL results. The optional generator's original entries and installed package identity must be preserved when it is actually run. Source review alone does not count as executing the package or training on its data.

## Direct Datawhale reuse, 2026-11-23

The unchanged function bodies `build_prompt_tokens`, `extract_last_boxed`, `soft_overlong_penalty` and constant `QUESTION_SUFFIX` come from `experiments/dapo/rollout.py` and `experiments/dapo/reward.py` at the pinned revision above. AST parity is checked by scripts/42_prepare_reference_probe.py. Original files are retained as audit snapshots in reports/reference_round1/upstream; they are not imported as a training backend. Their full Apache-2.0 license is preserved in THIRD_PARTY_LICENSES. Attribution remains to the Datawhale project and its contributors.

Local changes are kept in separate modules: reference_math.py adds unique terminal scalar, completion-only, EOS/truncation and existing tolerance safeguards; reference_probe.py isolates training questions and audits resumed samples. The new protocol is named datawhale_boxed_scalar_v1, uses binary 0/1 rewards and the existing numeric grammar, and does not execute upstream math_verify or use the upstream +/-1 scale. It is a scalar adaptation, not an exact reproduction of all Datawhale reward semantics. Old FINAL_ANSWER scores and the failed SFT gate remain unchanged. New-protocol GRPO training has not yet run; the copied overlong function has tests but has not yet been used in new-protocol RL.
## GSM8K reproduction (2026-11-27)

The new GSM8K runner uses the Apache-licensed Datawhale prompt suffix, boxed extractor and soft overlong penalty during real TRL training. Its training and evaluation records derive from OpenAI GSM8K, revision `740312add88f781978c0658806c59bc2815b9866`; the original OpenAI MIT notice accompanies the data in `THIRD_PARTY_LICENSES/gsm8k.txt`. The model weights come from the pinned Qwen repositories at runtime. The screenshot supplied the experimental design. No code or measurement was attributed to the screenshot's author.

## GRPO-Zero reference (2026-11-28)

[policy-gradient/GRPO-Zero](https://github.com/policy-gradient/GRPO-Zero/tree/d41bb486cfe4d58bf8dbb0b8f62b3c3102af9e74) publishes its source under [Apache-2.0](https://github.com/policy-gradient/GRPO-Zero/blob/d41bb486cfe4d58bf8dbb0b8f62b3c3102af9e74/LICENSE). We studied the output example and separate answer/format rewards in `countdown_task.py`, the on-policy objective in `grpo.py`, and the sampling and evaluation configuration. The GSM8K prompt experiments, demonstration, strict-score replay and paired comparisons are independently written. The runtime trainer remains TRL. The reference repository's Countdown scores are not GSM8K measurements.
