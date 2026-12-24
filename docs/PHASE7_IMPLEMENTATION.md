> **Status:** HISTORICAL — Phase 7 implementation handoff — evidence. See [`docs/INDEX.md`](INDEX.md) for the authoritative index.

# Phase 7 implementation handoff

Phase 7 uses two input artifacts. `rollouts.jsonl` remains the public v3 trace
and contains the task, reward, seed identity and analysis-safe trajectory. A
separate owner-only `training_traces.jsonl` contains only the token-level
evidence returned by the serving policy for each model turn.

The private record is accepted only when it contains the exact prompt token IDs,
generated token IDs and behaviour-policy log probabilities. Completion counts,
rendered text and re-tokenized transcripts are rejected. When
`training.capture_token_level: true`, the collector uses the native vLLM adapter
rather than the OpenAI-compatible endpoint. It calls the pinned local engine
with the same temperature, top-p, maximum token count, and request seed,
requesting `logprobs=1` without changing sampling. For each generated token ID,
the adapter selects the log probability stored under that exact ID in the
corresponding `CompletionOutput.logprobs` map. Missing IDs, missing
probabilities, incomplete responses, and length mismatches fail closed as
infrastructure-invalid attempts; text and usage counts are never used to
recreate token evidence. The collector requires `CUDA_VISIBLE_DEVICES=0` and
uses the configured local model path and revision. Before engine initialization,
it checks every local model file's Hugging Face download metadata against the
pinned commit and refuses missing or mismatched metadata.

The adapter passes the existing multi-turn message list to `LLM.chat`,
including assistant tool-call and tool-result messages. Tool parsing,
dispatch, grading, and public trace generation remain in the existing collector
loop. The raw `RequestOutput` is consumed only by the private trace extractor;
token IDs and log probabilities are not added to public v3 rows. Private trace
writing continues to enforce mode `0600`. The adapter deep-copies that message
history before calling vLLM: vLLM 0.6.1.post2 chat-template preprocessing
converts nested tool-call arguments from JSON strings to dictionaries in place.
Keeping that mutation out of the collector's history lets later turns parse the
same assistant tool-call messages again.

The synchronous native `LLM.chat` API cannot cancel an in-flight generation. If
it returns after the request timeout, the adapter discards it as
infrastructure-invalid; the timeout does not preempt GPU work already in
progress.

Native engine failures and responses without authentic token evidence are
persisted as `infrastructure_error` rows, with their cause in
`infrastructure_failure` and the top-level `error` left null. A generated
response that lacks training evidence records `model_executed: true`; those
rows are not graded or admitted to training groups.

Build the input manifest only after both files exist.

```bash
python scripts/build_phase7_input_manifest.py \
  --rollouts results/raw/<run>/rollouts.jsonl \
  --training-traces results/raw/<run>/training_traces.jsonl \
  --output results/phase7/input_manifest.json
```

The Phase 7 runner verifies both file hashes, source run identity, public/private
join keys, model and revision, task split, unique rollout IDs, unique sampling
seeds, reward order from the source rows, protocol values, and one-step safety
flags before importing the model stack or touching CUDA.

The approved protocol values are temperature `1.0`, top-p `1.0`, learning rate
`1e-5`, clip epsilon `0.28`, max gradient norm `1.0`, LoRA rank `32`, alpha
`64`, and weight decay `0.001`. The historical custom runner's weight decay
`0.0` is no longer accepted.

The runner records a checkpoint SHA-256, complete base and LoRA digest
manifests, strict adapter key equality, exact reload parameter equality, base
tensor equality after reload, and a bounded deterministic post-reload greedy
inference digest. This inference is a checkpoint-integrity probe. It is not
held-out evaluation and it does not generate a new rollout.

During training-time rescoring, the Qwen2 model computes vocabulary logits only
for the positions needed to score sampled generation tokens. This avoids
materializing unused prompt-position logits while preserving the same token
log-probabilities and gradients. The runner also enables non-reentrant
gradient checkpointing for LoRA training to reduce saved activation memory;
activations are recomputed during backward propagation.

No Phase 7 run is represented by the source archive. A fresh 3B rollout capture
is therefore required unless the original private token-level artifact can be
retrieved and independently hash-verified.
