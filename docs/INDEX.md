# Documentation Index

> **Status:** CURRENT — authoritative index of all documentation and ADRs.
> `AGENTS.md` is the sole agent entry point; this file indexes everything
> else. Status labels: `CURRENT / SUPERSEDED / HISTORICAL / DIAGNOSTIC-ONLY /
> NOT-EXECUTED`. On conflict, `AGENTS.md` and ADRs prevail.

## Authoritative

| Document | Status | Purpose |
|---|---|---|
| [`../AGENTS.md`](../AGENTS.md) | CURRENT | Sole authoritative entry point for agents: invariants, commands, prohibitions |
| [`CONSOLIDATION_REQUIREMENTS.md`](CONSOLIDATION_REQUIREMENTS.md) | CURRENT | Approved consolidation requirements (FINAL/APPROVED) and P0–P6 roadmap |
| [`CURRENT_PROJECT_STATUS.md`](CURRENT_PROJECT_STATUS.md) | CURRENT | Current project status snapshot (dated; verify against `AGENTS.md`) |
| [`TRAINING_READINESS.md`](TRAINING_READINESS.md) | CURRENT | Training readiness handoff; GRPO label: FEASIBILITY-PROVEN, NOT PRODUCTION-READY |
| [`MODULE_BOUNDARIES.md`](MODULE_BOUNDARIES.md) | CURRENT | Module responsibility matrix and import-boundary policy (enforced by `scripts/check_import_boundaries.py`) |
| [`PHASE5_FIXED_PROTOCOL.md`](PHASE5_FIXED_PROTOCOL.md) | CURRENT | Fixed experiment protocol governing evaluation |
| [`PHASE5_GPU_RESOURCE_RULES.md`](PHASE5_GPU_RESOURCE_RULES.md) | CURRENT | GPU resource rules |
| [`SETUP_NEW_MACHINE.md`](SETUP_NEW_MACHINE.md) | CURRENT | Setting up on a new machine |
| [`RUN_ON_A5000.md`](RUN_ON_A5000.md) | CURRENT | Running on an RTX A5000 |
| [`task_authoring_guide.md`](task_authoring_guide.md) | CURRENT | Writing a task (`task.yaml` is source of truth) |
| [`pinned_versions.md`](pinned_versions.md) | CURRENT | Pinned third-party versions |
| [`nemo_gym_notes.md`](nemo_gym_notes.md) | CURRENT | How NeMo Gym works and how the project plugs into it |
| [`heldout_seal.md`](heldout_seal.md) | CURRENT | Held-out split sealing (documentation of the seal; seal itself is `benchmark/heldout_seal.json`) |

## Historical / diagnostic (evidence — do not edit)

| Document | Status | Purpose |
|---|---|---|
| [`PHASE4_GRPO_AUDIT.md`](PHASE4_GRPO_AUDIT.md) | HISTORICAL | Phase 4 GRPO implementation audit |
| [`PHASE6B_SMOKE_PROTOCOL.md`](PHASE6B_SMOKE_PROTOCOL.md) | NOT-EXECUTED | Phase 6B smoke protocol — prepared, never executed |
| [`PHASE6F_DEFECT_REMEDIATION.md`](PHASE6F_DEFECT_REMEDIATION.md) | HISTORICAL | Phase 6F defect remediation |
| [`PHASE6J_WORKSPACE_PATH_EXPERIMENT.md`](PHASE6J_WORKSPACE_PATH_EXPERIMENT.md) | DIAGNOSTIC-ONLY | Phase 6J workspace-path diagnostic experiment |
| [`PHASE6K_WORKFLOW_PROCEDURE_EXPERIMENT.md`](PHASE6K_WORKFLOW_PROCEDURE_EXPERIMENT.md) | DIAGNOSTIC-ONLY | Phase 6K workflow-procedure diagnostic experiment |
| [`PHASE6L_MODEL_CAPACITY_3B.md`](PHASE6L_MODEL_CAPACITY_3B.md) | DIAGNOSTIC-ONLY | Phase 6L controlled model-capacity diagnostic (1.5B → 3B) |
| [`PHASE6M_TEST_RUNNER_CORRECTION.md`](PHASE6M_TEST_RUNNER_CORRECTION.md) | DIAGNOSTIC-ONLY | Phase 6M test-runner correction and diagnostic rerun |
| [`PHASE7_IMPLEMENTATION.md`](PHASE7_IMPLEMENTATION.md) | HISTORICAL | Phase 7 implementation handoff |
| [`PHASE8A_READINESS_REPORT.md`](PHASE8A_READINESS_REPORT.md) | HISTORICAL | Phase 8A readiness report |
| [`PHASE8_FINAL_COMPLETION_REPORT.md`](PHASE8_FINAL_COMPLETION_REPORT.md) | HISTORICAL | Phase 8 v3 final completion report (evidence) |
| [`PHASE_F3_OPTIMIZER_SMOKE.md`](PHASE_F3_OPTIMIZER_SMOKE.md) | HISTORICAL | Phase F3 optimizer-step smoke verification |
| [`PHASE_F4_CONTROLLED_UPDATE.md`](PHASE_F4_CONTROLLED_UPDATE.md) | HISTORICAL | Phase F4 controlled GRPO-style LoRA update |
| [`A5000_CARRY_FORWARD.md`](A5000_CARRY_FORWARD.md) | NOT-EXECUTED | Carry-forward items never executed on the A5000 machine |
| [`reward_v2_design.md`](reward_v2_design.md) | HISTORICAL | `reward_v2` design and component audit |
| [`trajectory_schema_audit.md`](trajectory_schema_audit.md) | HISTORICAL | Trajectory schema audit (Phase 2.2) |
| [`vram_notes.md`](vram_notes.md) | HISTORICAL | VRAM notes |
| [`HANDOFF_2026-08-03.md`](HANDOFF_2026-08-03.md) | HISTORICAL | Dated handoff snapshot (ephemeral class) |
| [`demo/cantonese_presentation_script.md`](demo/cantonese_presentation_script.md) | HISTORICAL | Presentation script |
| [`demo/code_walkthrough.md`](demo/code_walkthrough.md) | HISTORICAL | Code walkthrough |

## Root-level documents

| Document | Status | Purpose |
|---|---|---|
| [`../README.md`](../README.md) | CURRENT | Project overview |
| [`../AGENT_BUILD_SPEC.md`](../AGENT_BUILD_SPEC.md) | HISTORICAL | Build spec (archiving to `docs/archive/` in C8) |
| [`../HANDOFF.md`](../HANDOFF.md) | NOT-EXECUTED | Ephemeral status snapshot — not a specification (overwrite per session) |
| [`../PROGRESS.md`](../PROGRESS.md) | NOT-EXECUTED | Ephemeral progress snapshot — not a specification |
| [`../VERIFICATION_REPORT.md`](../VERIFICATION_REPORT.md) | HISTORICAL | CPU verification report (evidence) |

## ADRs (`docs/decisions/`)

| ADR | Status | Decision |
|---|---|---|
| [`0001-build-machine-has-no-nvidia-gpu.md`](decisions/0001-build-machine-has-no-nvidia-gpu.md) | Accepted | Build machine is not the target GPU machine |
| [`0002-nemo-gym-is-an-optional-extra.md`](decisions/0002-nemo-gym-is-an-optional-extra.md) | Accepted | Core dependencies minimal; NeMo Gym is an optional extra |
| [`0003-python-version-policy.md`](decisions/0003-python-version-policy.md) | Accepted | Python 3.12 is the floor; no interpreter version pinned |
| [`0004-task-yaml-is-the-source-of-truth.md`](decisions/0004-task-yaml-is-the-source-of-truth.md) | Accepted | `task.yaml` is the source of truth |
| [`0005-build-our-own-environment-rather-than-reuse-swe-agents.md`](decisions/0005-build-our-own-environment-rather-than-reuse-swe-agents.md) | Accepted | Build own environment rather than reuse NeMo Gym SWE agents |
| [`0006-normalise-reward-against-the-measured-floor.md`](decisions/0006-normalise-reward-against-the-measured-floor.md) | Accepted | Normalise reward against the measured per-task floor |
| [`0007-multi-turn-rollout-adapter-and-unscorable-rollouts.md`](decisions/0007-multi-turn-rollout-adapter-and-unscorable-rollouts.md) | Accepted | Multi-turn rollout adapter; unscorable rollouts |
| [`0008-phase-7-uses-3b-not-1p5b.md`](decisions/0008-phase-7-uses-3b-not-1p5b.md) | Accepted | Phase 7 uses the pinned 3B arm, not 1.5B |
| [`0009-r1-context-budget-v2-reverted.md`](decisions/0009-r1-context-budget-v2-reverted.md) | Accepted | R1: context_budget v2 reverted; frozen v1 authoritative |
