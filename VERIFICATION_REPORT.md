# CPU Verification Report

## Package baseline

This package starts from GitHub commit `cf6bf0b1d78429b8380005dea06d2c374fa36619` on `phase7-gpu-validation`.
The local package commit contains CPU-safe packaging and smoke-harness corrections. It does not contain model weights, private evidence, credentials, caches, or generated evaluation outputs.

## Checks run in this environment

The focused Phase 8 CPU suite was executed with the repository project virtual environment:

```text
/workspace/scratch/482526060d41/fyp-main-work/.venv/bin/python -m pytest \
  analysis/tests/test_phase8_authorization.py \
  analysis/tests/test_phase8_gpu_smoke.py \
  analysis/tests/test_phase8_execution.py \
  analysis/tests/test_phase8_input_provenance.py \
  training/tests/test_vllm_adapter.py -q
```

Result:

```text
87 passed in 0.66s
```

The authorization regression tests cover the non-root `gpuusers` design using
mocked group membership and real user-owned mode-0400 temporary files. A real
Polyverse `gpuusers` membership check remains an environment-dependent
deployment check.

Static checks run on the complete source tree:

```text
ruff check .       All checks passed
ruff format --check .   163 files already formatted
git diff --check  passed
```

## Checks not completed here

The complete repository suite was attempted. It reported 13 failures caused by unavailable historical Phase 6 evidence, the repository-local `.venv` expected by interpreter regression tests, and absent Phase 7 checkpoint/model artifacts. Those failures are environment/evidence availability failures, not represented as passing results.

`phase8_cpu_preflight.py --verify` was also attempted. It could not verify the frozen manifest because this source-only environment does not contain the Phase 7 checkpoint and does not have the historical commit object required by the manifest until the repository history is fetched. No preflight pass is claimed here.

No GPU device was used. No tokenizer, model, vLLM engine, LoRA adapter, training process, task rollout, held-out task, or evaluation run was executed.

## GPU authorization requirement

GPU 0 compatibility remains unverified. The administrator must issue a purpose-specific external authorization artifact bound to the final evaluator commit, manifest SHA-256, evaluation-input digest, GPU index 0, and `phase8_v3_gpu_smoke` before running `scripts/phase8_gpu0_smoke.py`.
