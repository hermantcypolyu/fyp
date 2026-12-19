# Phase 8A Readiness Report

## Status

**Phase 8A infrastructure implemented and CPU-verified.**
This is not Phase 8B or Phase 8C readiness: no GPU inference was run and no
performance result was produced.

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

The implementation does not load a model, run inference, use an optimizer, or
create a sandbox by itself. Sandbox isolation remains in the existing
`EpisodeSession`/`Sandbox.start()` path, and the frozen manifest requires a fresh
sandbox for every arm/rollout pair.

## Validation manifest

- 25 validation tasks
- 8 matched rollout indices per task
- 200 episodes per arm in the eventual Phase 8C plan
- 400 episodes total
- 200 base/LoRA pair keys
- `bugfix_offbyone_pagination` excluded
- no held-out task IDs

## Changed files

- `analysis/phase8_evaluation.py`
- `analysis/tests/test_phase8_evaluation.py`
- `configs/eval/phase8_validation.yaml`
- `configs/eval/phase8_validation_manifest.json`
- `scripts/phase8_cpu_preflight.py`
- `docs/PHASE8A_READINESS_REPORT.md`

## CPU test results

- Focused Phase 8 tests: `9 passed`
- Full repository CPU suite: new/Phase 8 tests passed; 6 pre-existing historical
  artifact failures remained in the checkout:
  - 2 historical rollout progress-data failures
  - 4 missing Phase 6I evidence-directory failures
- Ruff lint: `All checks passed`
- Ruff format: `156 files already formatted`
- Manifest verification: `Phase 8A CPU preflight passed`

## Remaining blockers

- Fresh GPU base-vs-LoRA rollouts have not been generated.
- Phase 8B host preflight and Phase 8C execution remain unauthorized.
- Held-out evaluation remains sealed and must not be run during Phase 8A.
- No Phase 8 performance result or improvement claim exists.

## Exact next GPU 0 preflight command

Run this only after implementation is committed and the host is ready for a
read-only preflight:

```bash
cd /home/hermanyeung/fyp-phase7-tracked && \
git status --short && \
CUDA_VISIBLE_DEVICES=0 uv run python scripts/check_heldout_seal.py && \
CUDA_VISIBLE_DEVICES=0 uv run python scripts/phase8_cpu_preflight.py \
  --verify --require-clean-git --compute-base-snapshot-hash
```
