# Module Boundaries

> **Status:** CURRENT — module responsibility matrix and import-boundary
> policy. `AGENTS.md` and ADRs prevail on conflict.

## Responsibilities

| Package | Owns | Must not |
|---|---|---|
| `benchmark/` | Task definitions (`task.yaml` is the source of truth), seals, task loading, scoring fixtures | Import any other project package; import GPU/gym frameworks |
| `envs/` | Sandbox and tool execution, gym environment adapters | Import `analysis`, `training`, or `scripts` (one grandfathered exception, below); import GPU frameworks |
| `rewards/` | Reward computation (`reward_v1`/`reward_v2` coexist immutably) | Import `envs`, `training`, `analysis`, `benchmark`, or `scripts` |
| `analysis/` | Read-only analysis of results and frozen evidence; context-budget accounting | Import `benchmark`, `envs`, `training`, or `scripts`; mutate frozen evidence |
| `training/` | Training orchestration (GRPO feasibility-proven, not production-ready) | Import the CPU core (`benchmark`, `envs`, `rewards`, `analysis`); talk to the core only through explicit contracts / files |
| `scripts/` | Thin CLI entry points (`evaluate_phase8.py`, `collect_baseline_rollouts.py`, …) | Hold domain logic that belongs in a package; import rules are unrestricted by design |

Layout and import paths are stable: no `src/` migration, no moving modules
to satisfy these rules.

## Allowed project-package imports

| Source ↓ / target → | `benchmark` | `envs` | `rewards` | `analysis` | `training` | `scripts` |
|---|---|---|---|---|---|---|
| `benchmark` | ✓ | — | — | — | — | — |
| `envs` | ✓ | ✓ | ✓ | — | — | ✳ |
| `rewards` | — | — | ✓ | — | — | — |
| `analysis` | — | — | ✓ | ✓ | — | — |
| `training` | — | — | — | — | ✓ | — |
| `scripts` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

Framework rules (CPU/GPU and gym separation):

- GPU frameworks (`torch`, `vllm`, `trl`, `nemo_rl`, `unsloth`): only
  `training` and `scripts`.
- Gym frameworks (`nemo_gym`, `responses_api_agents`, `resources_servers`):
  only `envs` and `scripts`.
- Other third-party imports are dependency-classification concerns (C5),
  not boundary violations.

## Grandfathered exception (✳)

Exactly one existing violation is grandfathered, per owner decision Q2:

- Source: `envs/coding_env/swe_gym_verifier.py`
- Import: `scripts.verify_swe_gym_pilot`

Rationale: pre-existing helper shared between the verifier and the pilot
script; relocating it would change import paths and Phase 8 tooling. The
exception matches **exact source file + exact imported module only** — any
other `scripts.*` import from `envs`, or any other import added to that
file, fails the lint. Follow-up: refactor the helper into a neutral package
in a separate, explicitly approved ticket; then delete this exception.

## Enforcement

- `scripts/check_import_boundaries.py` — AST-based (detects direct,
  aliased, and relative imports, resolved to absolute modules). Run via
  `uv run python scripts/check_import_boundaries.py` (exit 1 on any
  violation) or through `analysis/tests/test_import_boundaries.py` in
  `make test`. Dynamic imports (`importlib`) are not detected; review
  covers those.
- Scope: implementation modules only. Test files (any `tests/` directory)
  are exempt — tests legitimately cross boundaries. `benchmark/tasks/**`
  are vendored task-fixture repositories (data, including sealed
  held-out content), not project modules, and are not parsed.
- New exceptions require an ADR and an exact `(file, module)` entry in
  `GRANDFATHERED`. Directory- or package-level exemptions are prohibited.
