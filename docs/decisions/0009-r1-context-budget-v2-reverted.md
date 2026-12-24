# 0009 — R1: uncommitted `context_budget.py` v2 reverted; frozen v1 remains authoritative

- **Status:** **Accepted**
- **Date:** 2026-12-24
- **Milestone:** Gate 1 (consolidation authorization, per `docs/CONSOLIDATION_REQUIREMENTS.md` §9)
- **Affects:** `analysis/context_budget.py`, `configs/eval/phase8_context_policy.json`,
  `scripts/phase8_cpu_preflight.py`, Phase 8 evaluation provenance
- **Supersedes nothing.** Records the disposition of the R1 investigation (Q-C1/Q-C2).

## Context

Before consolidation, the working tree carried an uncommitted, half-finished
migration of `analysis/context_budget.py` from context-policy version v1
(`phase8_structured_context_v1`) to v2. It renamed version strings and added a
monotonicity fail-closed guard, but left `analysis/phase8_evaluation.py`,
`configs/eval/phase8_context_policy.json`, and the checks in
`scripts/evaluate_phase8.py` still expecting v1. The frozen Phase 8 manifest
binds the v1 file hash, so the working tree failed `scripts/phase8_cpu_preflight.py`
and could not run against the frozen policy.

## Investigation (read-only, Q-C1/Q-C2)

- The v2 guard returns the original messages with `compacted=False`,
  `within_budget=False`, `reasons=["compaction_not_monotonic"]` when the
  compacted probe is not strictly smaller. It masks the more informative
  `could_not_fit_budget` reason and discards structured-record evidence.
- Existing test suite, run with no-write flags: **47 tests collected, 46 passed,
  1 failed** — `test_structured_compaction_fails_closed_when_recent_json_arguments_cannot_fit`
  expected `could_not_fit_budget` but received `['compaction_not_monotonic']`.
- retry1 evidence is uniformly v1 (run manifest and `evaluation_progress` bind
  `phase8_structured_context_v1`); no P0 run used v2.

## Disposition: REVERT

The uncommitted v2 was reverted to HEAD v1 (`fdda74a`). Promotion was rejected:
it would require a coordinated change across the policy JSON, evaluation
constants, checks, and manifest regeneration under a separate research
authorization. After the revert, all 47 context-budget tests pass and the
Phase 8 CPU preflight passes.

Verified hashes:

| Artifact | SHA-256 |
|---|---|
| Frozen v1 `analysis/context_budget.py` (HEAD) | `f3e35744160912e15dea112777d37c9ebf04e172b99c265baa5f8d00ea5c8fd9` |
| Original v2 `analysis/context_budget.py` (discarded) | `b7c04594241203979ddc89825d71d92a4a96e8aba7f47df15f7a85518fd8f26a` |
| Complete v2 diff vs HEAD (75 lines, +32/−4, 5 hunks) | `8bf63b1705aef4a7b1100378b4c92571fc05e17d77d53a2b7d2a51d588927670` |
| `configs/eval/phase8_validation_manifest.json` | `329844caded432591affc5c2a48ea01a8061e2791bb9096b28e1b827b0715d34` |
| `benchmark/heldout_seal.json` | `e9126c9497f43bb38359176c3d39c2ba2d4974fd2251c17da52fc332288d3c70` |
| `configs/eval/phase8_context_policy.json` | `2745852b6d9e45d50641de572c35d863e32c671d8b4a2c74d9140949d631dba9` |

## Evidence preservation

The revert initially discarded the only copy of the v2 diff. The complete
diff was later recovered from the OpenCode session database
(`~/.local/share/opencode/opencode.db`, two independent tool-output records),
verified by SHA-256 against the values above, and confirmed by applying it to
HEAD v1 in a temporary directory outside the repository: the result hashes
exactly to the original v2 file. The recovered diff is preserved outside the
repository at `~/opencode-recovery-tmp/recover/p1.diff` (machine-local, not
committed). No research evidence was modified in the process.

## P0 completion caveats

P0 (Phase 8 Base vs LoRA paired evaluation, retry1) was declared complete by
the project owner under frozen rules, **with caveats** recorded here:

- `evaluation_progress.json`: `planned_pair_count` 2, `completed_pair_count` 2,
  `arm_rows` `base_3b` 2 / `phase7_lora_3b` 2 — but `final_effect_available: false`.
- One infrastructure failure was recorded during the run
  (`context_budget_exceeded`).

Consolidation must not claim a Phase 8 final effect that does not exist.

## Decision

Frozen v1 `analysis/context_budget.py` (hash above) is authoritative. The v2
migration is abandoned as an uncommitted change; any future retry requires a
separate research ticket, coordinated policy/version/manifest changes, new
regression tests, and explicit project-owner authorization. Gate 1
authorization covers only the consolidation branch and documentation commits
recorded here — no consolidation implementation.
