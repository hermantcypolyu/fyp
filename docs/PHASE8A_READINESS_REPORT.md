# Phase 8A Readiness Report

## Status

**CPU implementation and preflight are verified; GPU evaluation remains blocked.**
No v3 model inference, model load, evaluation rollout, or training has run.
This report does not claim Phase 8 READY or any model improvement. Phase 8 v2
artifacts remain unchanged and are not admissible as v3 evidence.

## Audit baseline and manifest identity

- Historical audited authorization remediation baseline:
  `ed6af13cf1a837a221750346565b843c9e831819`
- Current smoke-remediation implementation base:
  `9c4d0196093187355f5caf6ffbb631ebafaf0ba6`
- Branch: `phase7-gpu-validation`
- Manifest provenance scheme: `phase8_source_files_sha256_v2`; it hashes the
  explicit implementation source list and records the audited base commit.
  The manifest itself is excluded to avoid circular hashing.
- Evaluation-input scheme: `phase8_task_trees_and_runtime_files_sha256_v1`.
  The synchronized smoke-remediation manifest binds 264 file hashes: 232 files
  in the frozen 25 selected train-task trees and 32 explicitly selected runtime
  files, including `scripts/phase8_gpu0_smoke.py`.
- Evaluation-input digest:
  `a46fe66f818d6398679193031efc994fbbe8708b59fed9ef771cfab310e57f7d`
- Validation manifest SHA-256:
  `57d0b509e04f3f207918e8eb6c77a5dbca5ba8158c1d67b06f7430167c3fbc51`
- Context-policy SHA-256:
  `2745852b6d9e45d50641de572c35d863e32c671d8b4a2c74d9140949d631dba9`
- Phase 7 adapter checkpoint SHA-256:
  `073e609435a14d7edcd53974028714b61dd5eb4f63398d1fd0376a5d1e3b388b`
- The manifest preserves 25 train-only tasks and 8 seeds per task (200 matched
  task/seed entries); the held-out split is disabled.

The evaluation-input boundary covers every file under each selected task tree,
including repository files, task YAML, tests, smoke tests, and solutions, plus
an explicit runtime dependency list. That list includes grading and task
loading code, tool definitions, resource limits, runtime configuration,
`pyproject.toml`, `uv.lock`, and the SWE-Gym verifier entry point. Paths are
canonical relative paths, ordered deterministically, and hashed by file
contents. Symlinks and special files fail closed.

The fingerprint scan inventories paths and file/directory identity metadata
before hashing and re-enumerates after hashing. It rejects membership,
identity, or metadata changes observed during the scan. Evaluation authorization
also requires a clean Git checkout. This reduces snapshot inconsistency but is
not a filesystem snapshot: a privileged actor capable of carefully timed
mutations, or an ABA change between checks, remains outside this process-level
guarantee. A read-only filesystem snapshot would be required for stronger
concurrent-mutation isolation.

## GPU authorization and threat model

GPU inference is disabled unless an operator supplies a separately issued
authorization artifact. The old mutable Python Boolean is removed. The CLI
requires both `--execute-inference` and `--authorization-file`; direct calls to
`run_evaluation()` and `_load_engine()` validate the same artifact before
inference/model dispatch. The artifact must bind:

- The exact clean evaluation commit.
- The exact validation-manifest SHA-256.
- The manifest's evaluation-input digest.
- GPU index `0`.
- Purpose `phase8_v3_gpu_smoke` or `phase8_v3_inference`, with exact
  purpose enforced per execution path.
- An explicit non-empty `operator_approval` record.

Purpose separation is fail-closed: `phase8_v3_gpu_smoke` authorizes only
`scripts/phase8_gpu0_smoke.py`; `phase8_v3_inference` is required by the full
Phase 8 evaluator. Smoke authorization cannot authorize
`run_evaluation()` or `_load_engine()` with its default full-evaluation scope,
and full-inference authorization cannot authorize the smoke harness.

The artifact is a UTF-8 JSON object, at most 64 KiB, installed outside the
repository as a root-owned, read-only regular file with one link. Every parent
directory must be root-owned and not group/world writable; symlinks are
rejected. The root account is the external issuer/trust boundary. No signing
key infrastructure is introduced, and **no authorization artifact has been
issued**. `--execute-inference` alone is not authorization.

This design prevents accidental execution and ordinary unauthorized CLI/direct
entry-point calls that lack a root-issued artifact. It is not tamper-proof
against arbitrary malicious Python code running with the same OS privileges:
such code can bypass or replace in-process checks or invoke a GPU API directly.
Protection against that threat requires an external launcher/service and OS
device-access controls (for example, a dedicated account/container restricted
to GPU 0). No such enforcement boundary is currently configured.

GPU training remains prohibited. Any later GPU 0 inference still requires a
separate operator authorization bound to the committed implementation and
current manifest; this report grants none.

## CPU verification

The prior execution report recorded **131 passing CPU tests**, Ruff success,
and a passing preflight. Those results remain attributed to that execution
report. In this source-only packaging environment, the focused Phase 8 CPU
suite was independently run and produced **82 passed, 1 skipped**. The skipped
test requires a root-owned POSIX authorization filesystem. Ruff and formatting
checks passed, and `git diff --check` passed. The complete repository suite and
manifest preflight were not independently certified here because historical
evidence and the Phase 7 checkpoint/model artifacts are absent from this
source-only checkout. No unexecuted check is represented as passed.

The Phase 8 v2 artifacts were checksum-checked and remain unchanged:

- `run_manifest.json`:
  `bd6062e38c06f736c298c651e562af13dc6a9afcc7b76b968cd4f8738361241c`
- `infrastructure_failures.jsonl`:
  `96892aaa80dd0e222643dbdb3481b7b80c4fd709899bca006ea29271fa13e465`

These are CPU/fake-transport regressions. They do not establish compatibility
with the actual tokenizer, vLLM runtime, GPU 0, or model snapshot.

## Runtime limitations and readiness

- No Phase 8 v3 rollout or pair has been collected.
- Pinned tokenizer/vLLM runtime compatibility and GPU 0 model loading remain
  unverified.
- No operator authorization artifact exists; GPU inference is blocked.
- Held-out evaluation remains prohibited.
- No Phase 8 result or improvement claim exists.

**Readiness:** CPU provenance and policy checks are verified; runtime
compatibility is unverified; evaluation authorization is **not granted**.

## CPU-only manifest preflight

Run after committing the implementation, with all GPUs hidden:

```bash
cd /home/hermanyeung/fyp-phase7-tracked && \
CUDA_VISIBLE_DEVICES='' \
  uv run python scripts/phase8_cpu_preflight.py --verify --require-clean-git
```

This verifies the manifest, checkpoint, Git provenance, and held-out seal. It
does not load a model or execute GPU inference.
