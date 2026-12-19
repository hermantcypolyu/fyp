# Phase 8A Readiness Report

## Status

**Phase 8A CPU infrastructure and the Phase 8 paired execution engine are implemented.**
The execution engine has not been run on GPU. This is not Phase 8B preflight
approval or Phase 8C evaluation readiness: no GPU inference or performance
measurement has been performed.

## Verified repository facts

- Branch: `phase7-gpu-validation`
- Git commit used by the frozen manifest:
  `6093454e261b88c0738f02a0bb3aeab1cbc0988b`
- The reported manifest SHA-256 at the first implementation handoff was
  `697671afc1b5d72e24adb1a27e4c1a324c98dbc5cd2c23d63f879f53fe2207c6`.
- The Phase 7 adapter checkpoint tree SHA-256 was verified as
  `073e609435a14d7edcd53974028714b61dd5eb4f63398d1fd0376a5d1e3b388b`.
- The pinned Phase 7 training task was
  `bugfix_offbyone_pagination`; it is excluded from the frozen 25-task validation
  allowlist.
- The Phase 8 primary metric is macro-averaged `reward_v1`, with task-cluster
  bootstrap and paired sign-flip analysis.
- The held-out seal remains sealed and is checked without opening held-out task
  contents.

## Evaluator architecture

- `analysis/phase8_evaluation.py` implements Phase 7 artifact verification,
  train-only allowlist construction, held-out ID/path denial, dual-arm identity
  definitions, matched seed scheduling, pair-key validation, infrastructure-invalid
  rejection, task-level paired differences, cluster bootstrap, and sign-flip testing.
- `scripts/phase8_cpu_preflight.py` is a CPU-only preflight and immutable-manifest
  builder/verifier.
- `configs/eval/phase8_validation.yaml` pins both arms to the 3B base revision,
  reward_v1, shared prompt/tools/verifier, 8 seeds per task, direct transport,
  and all training/GPU-mutation guards.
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
by different evaluator/harness code.

CPU regression coverage checks base-vs-LoRA request routing and identical
sampling, inference-mode wrapping, held-out path denial, per-episode session
isolation, trace identity checks, and that verifier output is absent from later
agent prompts. These checks use fakes and do not load a model or execute GPU
inference.

## Validation manifest

- 25 validation tasks
- 8 matched rollout indices per task
- 200 episodes per arm in the eventual Phase 8C plan
- 400 episodes total
- 200 base/LoRA pair keys
- `bugfix_offbyone_pagination` excluded
- no held-out task IDs

## Phase 8 execution-engine changes

- `scripts/evaluate_phase8.py` (new paired inference runner)
- `analysis/tests/test_phase8_execution.py` (new CPU regression tests)
- `analysis/phase8_evaluation.py` (strict train-only task/path denial)
- `scripts/phase8_cpu_preflight.py` (frozen manifest and seed/guard checks)
- `scripts/collect_baseline_rollouts.py` (optional arm checkpoint identity)
- `training/vllm_adapter.py` (optional vLLM LoRA request routing)
- `docs/PHASE8A_READINESS_REPORT.md`

## CPU test results

- Focused Phase 8 tests: `9 passed`
- Extended CPU compatibility suite: `45 passed`, including the Phase 8
  protocol/analysis, execution-engine, native vLLM adapter, and Phase 6
  collector regression tests
- Full repository CPU suite: new/Phase 8 tests passed; 6 pre-existing historical
  artifact failures remained in the checkout:
  - 2 historical rollout progress-data failures
  - 4 missing Phase 6I evidence-directory failures
- Ruff lint: `All checks passed`
- Ruff format: changed Python files pass `ruff format --check`
- Manifest verification: `Phase 8A CPU preflight passed`

## Remaining blockers

- Fresh GPU base-vs-LoRA rollouts have not been generated.
- Phase 8B host preflight and Phase 8C execution remain unauthorized.
- The new code and report must be committed before the clean-tree GPU preflight
  command can succeed.
- GPU 0 visibility, local vLLM version, and model-load compatibility are not
  verified by the CPU tests or CPU manifest preflight.
- Held-out evaluation remains sealed and must not be run during Phase 8A.
- No Phase 8 performance result or improvement claim exists.

## Exact next GPU 0 preflight command

Run this only after implementation is committed and the host is ready for a
read-only preflight:

```bash
cd /home/hermanyeung/fyp-phase7-tracked && \
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  uv run python scripts/evaluate_phase8.py --preflight-only --require-clean-git
```

## Future inference commands (not authorized or executed here)

After separate GPU-inference authorization and a successful preflight, execute
the first matched train-only pair. This is a real inference command:

```bash
cd /home/hermanyeung/fyp-phase7-tracked && \
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  uv run python scripts/evaluate_phase8.py --execute-inference --pair-limit 1 --require-clean-git
```

If that pair is valid, continue the same immutable run without resampling it:

```bash
cd /home/hermanyeung/fyp-phase7-tracked && \
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  uv run python scripts/evaluate_phase8.py --execute-inference --resume --require-clean-git
```

Neither command has been run. A one-pair smoke test is not a final Phase 8
result; the evaluator only writes paired statistical analysis after all 200
scheduled pairs are complete.
