# Phase 8A Readiness Report

## Status

**The Phase 8 paired execution engine is implemented; one matched pair has run.**
The first pair is valid but does not constitute a complete evaluation. Resume of
the original `phase8_train_validation_3b_paired_v1` run remains blocked by the
execution-source provenance guard. A validated `--run-id` option now permits a
new run under a separate, fresh directory; no performance conclusion or Phase 8
readiness claim is supported.

## Verified repository facts

- Branch: `phase7-gpu-validation`
- Git commit used by the frozen manifest:
  `6093454e261b88c0738f02a0bb3aeab1cbc0988b`
- The reported manifest SHA-256 at the first implementation handoff was
  `697671afc1b5d72e24adb1a27e4c1a324c98dbc5cd2c23d63f879f53fe2207c6`.
- The Phase 7 adapter checkpoint tree SHA-256 was verified as
  `073e609435a14d7edcd53974028714b61dd5eb4f63398d1fd0376a5d1e3b388b`.
- The first Phase 8 pair artifact records task `bugfix_dotenv_bom_prefix`,
  rollout index `0`, matched seed `512408944`, reward `-1.0` in each arm, and
  no infrastructure failure. The frozen validation manifest contains 200 pairs.
- The pair spans 38.14618 seconds from the base row start to the LoRA row finish;
  that single observation is only a rough runtime basis.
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
by different evaluator/harness code. Public `rollouts.jsonl` projections are
rebuilt only after their existing rows are verified as a prefix of immutable
attempts; a mismatch, symlink, or stale temporary file fails closed.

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
- Phase 8 run-identity, execution, and protocol tests: `30 passed`, including
  safe CLI parsing/default, fresh-directory isolation, provenance digest binding,
  completed-pair reuse, invalid/incomplete artifacts, frozen seed/provenance
  mismatch, duplicate pair identity, and public-trace overwrite protection
- Full repository CPU suite: new/Phase 8 tests passed; 6 pre-existing historical
  artifact failures remained in the checkout:
  - 2 historical rollout progress-data failures
  - 4 missing Phase 6I evidence-directory failures
- Ruff lint: `All checks passed`
- Ruff format: changed Python files pass `ruff format --check`
- Manifest verification: `Phase 8A CPU preflight passed`

## Run identity and remaining blockers

- `--run-id` defaults to the legacy `phase8_train_validation_3b_paired_v1` name
  for CLI compatibility. New work must pass a distinct safe ID; the proposed
  `phase8_train_validation_3b_paired_v2` output directory was confirmed absent
  during implementation.
- IDs are restricted to 1-64 lowercase letters/digits, start with a letter,
  and use underscore-separated segments. Every output path and rollout identity
  derives from the selected ID. A new run refuses any existing output directory;
  resume only reads the selected ID's directory and never falls back to another.
- The run manifest binds the ID to the evaluator Git commit and source SHA-256,
  frozen validation-manifest SHA-256, pinned base revision, and LoRA checkpoint
  SHA-256. Resume re-verifies these values and rejects mismatches. Attempt, pair,
  failure, and public trace identities carry the same run ID.
- The original v1 run remains immutable and cannot be resumed with changed
  evaluator provenance. The v2 run-ID change does not rewrite, migrate, or
  resume those artifacts.

- 199 of 200 matched pairs remain.
- The saved run manifest pins commit `c7fd8e5d513889d3fbad48d97e94284ec50cba71`.
  The current evaluator source hash differs at `scripts/evaluate_phase8.py`.
  The CLI rejects resume; do not bypass these checks or edit the existing
  results. A fresh run is a separate experiment and will have its own provenance.
- GPU 0 visibility, local vLLM version, and model-load compatibility are not
  re-verified in this audit.
- Held-out evaluation remains sealed and must not be run during Phase 8A.
- No complete Phase 8 result or improvement claim exists.

## Exact fresh one-pair GPU 0 verification command

Run only after the implementation is committed and GPU 0 inference is separately
authorized. This does not resume v1, and is only a one-pair inference smoke test,
not the complete Phase 8 evaluation:

```bash
cd /home/hermanyeung/fyp-phase7-tracked && \
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  uv run python scripts/evaluate_phase8.py --execute-inference \
    --run-id phase8_train_validation_3b_paired_v2 --pair-limit 1 --require-clean-git
```

## Existing-run resume status

**There is no safe command to resume the existing run in the current state.**
Do not pass `--resume` with v2; it has no existing run directory. The old v1
artifacts remain blocked by the provenance mismatch. Do not alter the saved
manifest/results to force continuation.
