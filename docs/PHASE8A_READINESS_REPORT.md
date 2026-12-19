# Phase 8A Readiness Report

## Status

**Phase 8 v3 CPU infrastructure is implemented and its CPU preflight passes.**
No v3 model inference or evaluation has run. The existing v2 run remains
immutable, including its context-budget failure; its 78 valid matched pairs are
not v3 evidence. This report does not claim Phase 8 READY or any model
improvement.

## Verified repository facts

- Branch: `phase7-gpu-validation`
- Manifest provenance uses the non-circular
  `phase8_source_files_sha256_v1` scheme: it pins the reviewed implementation
  base commit and hashes a fixed source list, excluding the manifest itself.
  The base commit is `d434481b1096c82ef1aea2b62e459569110c6751`. Run artifacts
  separately bind the exact evaluator commit and source hashes.
- The regenerated v3 validation manifest SHA-256 is
  `2e72cd13d535cd6989ff66baf5e4ed378120a45c8156ba4a1b420f730d9897ec`.
- The context-policy file SHA-256 is
  `2745852b6d9e45d50641de572c35d863e32c671d8b4a2c74d9140949d631dba9`.
- The Phase 7 adapter checkpoint tree SHA-256 was verified as
  `073e609435a14d7edcd53974028714b61dd5eb4f63398d1fd0376a5d1e3b388b`.
- The older v1 diagnostic pair records task `bugfix_dotenv_bom_prefix`,
  rollout index `0`, matched seed `512408944`, reward `-1.0` in each arm, and
  no infrastructure failure. It is not v3 evidence.
- The pinned Phase 7 training task was
  `bugfix_offbyone_pagination`; it is excluded from the frozen 25-task validation
  allowlist.
- The Phase 8 primary metric is macro-averaged `reward_v1`, with task-cluster
  bootstrap and paired sign-flip analysis.
- The held-out seal remains sealed and is checked without opening held-out task
  contents.
- The regenerated v3 manifest contains 25 train-only tasks and 200 matched
  task/seed entries. Its task list, full seed schedule, and seed-plan SHA-256
  are identical to the tracked pre-v3 manifest. The excluded Phase 7 task
  remains `bugfix_offbyone_pagination`.
- The v3 policy is `phase8_structured_context_v1`; the pinned Phase 7 checkpoint
  SHA-256 remains
  `073e609435a14d7edcd53974028714b61dd5eb4f63398d1fd0376a5d1e3b388b`.

## Evaluator architecture

- `analysis/phase8_evaluation.py` implements Phase 7 artifact verification,
  train-only allowlist construction, held-out ID/path denial, dual-arm identity
  definitions, matched seed scheduling, pair-key validation, infrastructure-invalid
  rejection, task-level paired differences, cluster bootstrap, and sign-flip testing.
- `scripts/phase8_cpu_preflight.py` is a CPU-only preflight and immutable-manifest
  builder/verifier.
- `configs/eval/phase8_validation.yaml` pins both arms to the 3B base revision,
  reward_v1, shared prompt/tools/verifier, 8 seeds per task, direct transport,
  and distinguishes CPU preflight without model loading, GPU 0 inference only
  after explicit authorization, and prohibited GPU training.
- `configs/eval/phase8_validation_manifest.json` freezes the 25 train-only task
  allowlist, task YAML hashes, seed schedule, arm identities, adapter identity,
  source hashes, and pinned model snapshot hash.

`scripts/evaluate_phase8.py` is the dual-arm execution entry point. It refuses to
load the model without explicit `--execute-inference`, checks the pinned model,
checkpoint, manifest, held-out seal, CUDA device, clean Git state and vLLM
version first, then uses one frozen vLLM engine with either no adapter or the
verified LoRA request. Every model request is under `torch.inference_mode()`;
the model is placed in eval mode and its parameters are frozen. The engine is
forced offline for Hugging Face and Transformers.

The evaluator reuses `run_one_rollout` for the established seven-tool harness,
prompt, token budgeting, verifier, reward_v1 and public trace v3. Each episode
opens a new `EpisodeSession`; grading occurs after the agent loop, and hidden
verifier output is not appended to a model prompt. Matched task/seed attempts are
written immutably before pair artifacts. Infrastructure-invalid attempts stop
the run and cannot be resumed or analysed as rewards. A one-pair execution can
be continued with `--resume` into the frozen full schedule. The run manifest
pins the execution commit and source hashes; resume refuses artifacts produced
by different evaluator/harness code. Public `rollouts.jsonl` projections are
rebuilt only after their existing rows are verified as a prefix of immutable
attempts; a mismatch, symlink, or stale temporary file fails closed.

CPU regression coverage checks base-vs-LoRA request routing and identical
sampling, inference-mode wrapping, held-out path denial, per-episode session
isolation, trace identity checks, and that verifier output is absent from later
agent prompts. These checks use fakes and do not load a model or execute GPU
inference. Structured context compaction preserves the system/task prompts,
replaces older complete tool-call/reply pairs with deterministic hash records,
and retains the latest four pairs. Exact chat-template token IDs are passed
directly to vLLM `generate`; returned prompt IDs are checked for equality.
Complete raw tool evidence is persisted in per-attempt owner-only immutable
sidecars. Sidecar parent directories are opened descriptor-relatively without
following symlinks, and resume verifies their directory identities and path
containment. Each private attempt binds its attempt ID, exact canonical prompt
token IDs, rendered prompt hash, and returned vLLM prompt-ID hash. Runtime
equivalence with the installed tokenizer/vLLM engine has not been exercised
because inference was not authorized.

## Validation manifest

- 25 validation tasks
- 8 matched rollout indices per task
- 200 episodes per arm in the eventual Phase 8C plan
- 400 episodes total
- 200 base/LoRA pair keys
- `bugfix_offbyone_pagination` excluded
- no held-out task IDs
- v3 run ID: `phase8_train_validation_3b_paired_v3`
- context policy SHA-256:
  `2745852b6d9e45d50641de572c35d863e32c671d8b4a2c74d9140949d631dba9`

## Phase 8 execution-engine changes

- `scripts/evaluate_phase8.py` (new paired inference runner)
- `analysis/tests/test_phase8_execution.py` (new CPU regression tests)
- `analysis/phase8_evaluation.py` (strict train-only task/path denial)
- `scripts/phase8_cpu_preflight.py` (frozen manifest and seed/guard checks)
- `scripts/collect_baseline_rollouts.py` (optional arm checkpoint identity)
- `training/vllm_adapter.py` (optional vLLM LoRA request routing)
- `analysis/context_budget.py` (exact renderer and structured history compaction)
- `analysis/tests/test_context_budget.py` (structured compaction regressions)
- `training/tests/test_vllm_adapter.py` (exact-token-ID generation-path regressions)
- `configs/eval/phase8_context_policy.json` (frozen v3 context policy)
- `docs/PHASE8A_READINESS_REPORT.md`

## CPU test results

- Focused context-budget, Phase 8 evaluation/execution, and native adapter CPU
  suites: `96 passed`
- Full repository CPU suite: new/Phase 8 tests passed; 6 pre-existing historical
  artifact failures were reported in an earlier checkout; the full repository
  suite was not rerun for this v3 implementation.
- Ruff lint: `All checks passed`
- Ruff format: changed Python files pass `ruff format --check`
- Manifest verification: `Phase 8A CPU preflight passed`
- Held-out seal verification: passed through the CPU preflight.
- Phase 8 v2 artifacts remain unchanged. The v2 `run_manifest.json` SHA-256 is
  `bd6062e38c06f736c298c651e562af13dc6a9afcc7b76b968cd4f8738361241c`; the
  v2 `infrastructure_failures.jsonl` SHA-256 is
  `96892aaa80dd0e222643dbdb3481b7b80c4fd709899bca006ea29271fa13e465`.

## Run identity and remaining blockers

- The fresh v3 run ID is `phase8_train_validation_3b_paired_v3`; v2 evidence is
  rejected as v3 input. The output directory is distinct, and fresh-run/resume
  checks remain bound to run ID, evaluator Git/source hashes, manifest hash,
  model revision, checkpoint hash, and context-policy hash.
- No v3 pairs have been executed. Actual tokenizer/vLLM runtime compatibility,
  GPU 0 model-load compatibility, and the complete 200-pair run remain
  unverified.
- Held-out evaluation remains sealed and must not be run during Phase 8A.
- The clean-Git execution preflight must pass before any evaluation starts.
- No complete Phase 8 result or improvement claim exists.

## Exact CPU-only preflight command

Run after the implementation is committed. This hides all GPUs and verifies
manifest, checkpoint, Git provenance, and held-out seal without loading a model:

```bash
cd /home/hermanyeung/fyp-phase7-tracked && \
CUDA_VISIBLE_DEVICES='' \
  uv run python scripts/phase8_cpu_preflight.py --verify --require-clean-git
```

## Existing-run resume status

**Do not resume v2 as v3.** Its context-budget infrastructure failure is
preserved and invalidates completion. A v3 evaluation must start in its fresh
run directory after separate authorization; no GPU inference was run here.
