# AGENTS.md — sole authoritative entry point for coding agents

RL of Small Coding Agents with Verifiable Rewards. If this file and any other
document conflict, this file and `docs/decisions/` (ADRs) prevail.

**Consolidation status:** requirements approved FINAL/APPROVED
(`docs/CONSOLIDATION_REQUIREMENTS.md`); Gate 1 documentation commits on branch
`consolidation`. Implementation proceeds only under explicit owner
authorization, one commit at a time.

## Hard invariants

- **Frozen evidence is immutable.** Files bound by provenance hashes, seals, or
  frozen configs — including `configs/eval/phase8_validation_manifest.json`,
  `benchmark/heldout_seal.json`, `configs/eval/phase8_context_policy.json`,
  `analysis/context_budget.py` (v1) — must not be moved, renamed, edited, or
  reformatted, even cosmetically, without a new provenance/manifest version and
  re-authorization. Verify with `uv run python scripts/phase8_cpu_preflight.py --verify`.
  See ADR `0009` (R1 v2 reverted; frozen v1 authoritative).
- **Training is FEASIBILITY-PROVEN, NOT PRODUCTION-READY** (GRPO). Never claim
  a complete/production RL pipeline. Upgrading requires the Training Maturity
  Gate, `docs/CONSOLIDATION_REQUIREMENTS.md` §7.
- **CPU/GPU separation.** The CPU core (`benchmark/`, `envs/`, `rewards/`,
  `analysis/`) never imports `torch`/`vllm`/`trl`/`nemo-rl`/`unsloth`.
  Training lives in `training/` as an optional GPU extra, talking to the core
  only through explicit contracts. `make check` never requires a GPU.
- **Layout stability.** Preserve top-level packages and import paths
  (`benchmark/`, `envs/`, `rewards/`, `analysis/`, `training/`, `scripts/`).
  No `src/` migration. The full responsibility matrix lands in C4
  (`docs/MODULE_BOUNDARIES.md`).
- **Benchmark truth.** `task.yaml` is the source of truth. Task content, gold
  patches, and hidden tests are never hand-edited; gold patches only via
  `make gold-patches` + `make verify-gold`. Sealed held-out tasks are immutable.
- **Dependencies.** Core stays tiny pure-Python (`pyyaml`, `jsonschema`,
  `numpy`). New dependencies need classification (core/dev/gym/gpu-training)
  and an ADR, entering only via `uv` + `uv.lock`. Vendored `nemo-gym` is
  never modified.
- **Data governance.** Git tracks manifests, hashes, aggregated summaries, and
  seal metadata only — never raw traces, checkpoints, eval outputs, or
  held-out contents. Evidence is write-once; never overwrite an existing
  evidence path.
- **No secrets, no real absolute paths, no non-allowlisted real endpoints** in
  tracked files (security gate, C5).

## Commands

- `make install` — `uv sync --extra dev` (CPU-only).
- `make check` — fast check: CPU-only, deterministic, offline, safe on a
  fresh clone: `seal-check + validate + test + lint + import-boundaries
  + security + phase8-preflight`.
- `make check-full` — fast check plus `verify-gold` and approved
  slow/integration checks. GPU targets are never part of either.
- `make validate` — schema-validate every task; `make new-task ID=…` — scaffold.
- `make gold-patches` / `make verify-gold` — regenerate and prove gold patches.
- `make test`, `make lint`, `make fmt` — tests and Ruff.
- Windows: `./make.ps1 <target>` mirrors the Makefile (CPU targets only).
- Phase 8 CPU verification: `uv run python scripts/phase8_cpu_preflight.py --verify`.
- GPU / gym: Linux only, explicit opt-in (`make smoke-gym`, GPU authorization
  gates in `scripts/evaluate_phase8.py`); never part of `make check`.

## How to do common things

- **Run evaluation:** Phase 8 entry point `scripts/evaluate_phase8.py`
  (GPU-gated); CPU provenance check first via `phase8_cpu_preflight.py --verify`.
- **Validate a task:** `make validate`; scaffold with `make new-task`.
- **Add/change a reward:** `rewards/` package, versioned (`reward_v1`/`reward_v2`
  coexist immutably, selected by manifest); never silently replace a version.
- **Check training status:** `docs/TRAINING_READINESS.md` + §7 of
  `docs/CONSOLIDATION_REQUIREMENTS.md`. Current label: FEASIBILITY-PROVEN,
  NOT PRODUCTION-READY.

## Documentation

- `docs/INDEX.md` — authoritative index of all documentation and ADRs, with
  status labels (`CURRENT / SUPERSEDED / HISTORICAL / DIAGNOSTIC-ONLY /
  NOT-EXECUTED`). This file links only to `CURRENT` documents and ADRs.
- `HANDOFF.md` and `PROGRESS.md` are **ephemeral status snapshots**, not
  specifications. Decisions go only to ADRs in `docs/decisions/`.
- `docs/CONFIGURATION_GOVERNANCE.md` — configuration classification, frozen
  registry, and modification rules (Q16).
- The original build spec is archived as HISTORICAL at
  `docs/archive/AGENT_BUILD_SPEC.md` (C8). It is not authoritative; this file
  and the ADRs prevail.
- One branch per task; no direct pushes to main; uncommitted work is never a
  deliverable.

## Prohibitions

No new research results, GPU experiments, unsealing held-out data, 7B models,
new ML frameworks, vendored `nemo-gym` edits, or incidental changes to frozen
Phase 8 evaluation/reward/verifier logic — each needs a separate, explicitly
approved research ticket.
