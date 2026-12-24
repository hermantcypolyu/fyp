> **Status:** HISTORICAL — Phase 8 final completion report — evidence. See [`docs/INDEX.md`](INDEX.md) for the authoritative index.

# Phase 8 v3 Final Completion Report

## Scope

This package begins at GitHub commit `cf6bf0b1d78429b8380005dea06d2c374fa36619`
on `phase7-gpu-validation`. The local changes are CPU-safe implementation and
packaging corrections. They preserve the frozen Phase 7 checkpoint identity,
the train-only Phase 8 protocol, the held-out seal, and the existing Git
history. No additional optimizer step was run. The archive retains the public
held-out seal metadata but excludes held-out task contents.

## Implemented changes

- Hardened `scripts/phase8_gpu0_smoke.py` so the caller must select
  `CUDA_VISIBLE_DEVICES=0`, the manifest is read through the secure repository
  boundary, the smoke authorization purpose is required, and base/LoRA routing
  is checked from the actual adapter state.
- Kept authorization before model loading and CUDA-dependent engine creation.
- Added cleanup-safe engine handling and bounded request timeout behavior.
- Corrected CPU smoke tests to model native base versus LoRA routing.
- Replaced the unnecessary root-owned authorization requirement with a
  non-root `gpuusers` authorization boundary, while retaining strict path,
  ownership, mode, link-count, digest, purpose, and GPU 0 checks.
- Added `scripts/issue_phase8_user_authorization.py` to create a user-owned
  mode-0400 artifact without sudo and included it in the 265-file provenance
  boundary.
- Updated the frozen validation manifest for the final smoke-harness source
  hash and evaluation-input digest.
- Corrected readiness documentation so historical agent-reported test counts
  are not presented as independently reproduced results.
- Added `VERIFICATION_REPORT.md` and `SOURCE_COMMIT.txt` for reproducibility,
  provenance, exclusion policy, and evidence status.

## Component status

| Component | Status | Evidence |
|---|---|---|
| Phase 7 protocol and checkpoint references | IMPLEMENTED_NOT_GPU_VERIFIED | Existing manifest, checkpoint identity, and source inspection; checkpoint bytes are intentionally excluded from this archive |
| Phase 8 train-only evaluator | IMPLEMENTED_AND_TESTED | Focused evaluator, provenance, resume, artifact, and analysis tests |
| Evaluation-input fingerprint and manifest validation | IMPLEMENTED_AND_TESTED | Input-provenance regression tests and manifest source inspection |
| Paired reward analysis | IMPLEMENTED_AND_TESTED | Task-cluster bootstrap and paired sign-flip tests |
| GPU authorization boundary | IMPLEMENTED_AND_TESTED | CPU authorization and direct-call regression tests; no authorization artifact was issued |
| GPU 0 vLLM/LoRA runtime compatibility | IMPLEMENTED_NOT_GPU_VERIFIED | Static API inspection and fake-engine smoke tests only |
| Full Phase 8 evaluation execution | BLOCKED_BY_ENVIRONMENT | Requires the pinned model, Phase 7 checkpoint, clean Polyverse checkout, and external authorization |
| Historical full-suite evidence | BLOCKED_BY_MISSING_EVIDENCE | Historical Phase 6 evidence and repository-local environment are absent here |

No component is classified as `NOT_IMPLEMENTED` within the authorized CPU-safe
scope. A real GPU smoke run and the full evaluation remain unexecuted by design.

## CPU verification performed

Focused command:

```bash
CUDA_VISIBLE_DEVICES='' /path/to/python -m pytest \
  analysis/tests/test_phase8_authorization.py \
  analysis/tests/test_phase8_gpu_smoke.py \
  analysis/tests/test_phase8_execution.py \
  analysis/tests/test_phase8_input_provenance.py \
  training/tests/test_vllm_adapter.py -q
```

Observed result in the build environment: **87 passed**. Ruff check, Ruff
format check, and `git diff --check` also passed. The complete repository suite and CPU preflight were attempted but
could not be certified because historical evidence, model/checkpoint artifacts,
and the repository-local virtual environment are not present in this source
package. See `VERIFICATION_REPORT.md` for the exact limitation.

## Polyverse deployment and verification

The archive must be unpacked into a fresh checkout. Do not copy model weights,
private evidence, credentials, caches, or generated results into the archive.
On Polyverse, with the pinned model and Phase 7 checkpoint already present:

```bash
cd /path/to/fyp
git checkout --detach cf6bf0b1d78429b8380005dea06d2c374fa36619
git apply /path/to/patch-or-copy-the-package-files
uv sync --extra dev
CUDA_VISIBLE_DEVICES='' uv run pytest -q
CUDA_VISIBLE_DEVICES='' uv run ruff check .
CUDA_VISIBLE_DEVICES='' uv run ruff format --check .
CUDA_VISIBLE_DEVICES='' uv run python scripts/phase8_cpu_preflight.py --verify --require-clean-git
```

The final smoke step is separate and requires the authorized Polyverse user in
the `gpuusers` group to create an external mode-0400 authorization file outside
the repository. The file binds the current UID, exact checkout commit,
manifest SHA-256, evaluation-input digest, GPU index `0`, and purpose
`phase8_v3_gpu_smoke`. Root or sudo access is not required:

```bash
uv run python scripts/issue_phase8_user_authorization.py \
  --authorization-file "$HOME/.phase8/authorization.json" \
  --purpose phase8_v3_gpu_smoke \
  --operator-approval "I authorize the bounded Phase 8 v3 GPU 0 smoke test."
timeout --signal=TERM --kill-after=30s 600s \
  env CUDA_VISIBLE_DEVICES=0 uv run python scripts/phase8_gpu0_smoke.py \
  --authorization-file "$HOME/.phase8/authorization.json"
```

This smoke command does not run coding tasks, training, held-out evaluation,
or the full evaluator. It produces compatibility evidence only. The 200-pair
Phase 8 evaluation requires a separate full-evaluation authorization and must
not use a smoke-purpose artifact.

## Final acceptance boundary

The source implementation and CPU-safe guards are packaged and tested within
the available environment. GPU runtime compatibility, authorization issuance,
and experimental outcome claims remain outside this package and require the
controlled Polyverse procedure above. No GPU result or model improvement claim
is made by this report.
