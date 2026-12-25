# Configuration Governance

> **Status:** CURRENT — configuration classification, frozen registry, and
> modification rules. Established in C9 (configuration governance). On
> conflict, `AGENTS.md` and ADRs prevail. Requirements source:
> `docs/CONSOLIDATION_REQUIREMENTS.md` §4.13 (Q16).

## 1. Classification taxonomy

Every configuration file carries one status. Status is recorded in the file's
header (where present) and in this document; do not infer it from a filename
alone — e.g. `configs/training/grpo_nemo_rl_a5000.yaml` is the CURRENT
training plan even though it is sized for an A6000 and names the historical
A5000.

| Status | Meaning |
|---|---|
| `CURRENT` | Live configuration; loaded or operated by current tooling. |
| `FROZEN` | Bound by a Phase 8 validation manifest, held-out seal, or provenance record. Immutable without a new manifest/seal version and re-authorization. |
| `SUPERSEDED` | Replaced by a named successor. Retained immutably for provenance; never deleted. |
| `HISTORICAL` | Evidence from a completed phase; retained, not a live input. |
| `DIAGNOSTIC-ONLY` | Smoke/diagnostic configuration, never a basis for a research claim. |
| `NOT-EXECUTED` | Written but never run. |
| `UNCLASSIFIED` | Classification requires evidence not yet available; do not assume. |

Current inventory (23 configuration files under `configs/`, plus
`benchmark/schema/task.schema.json`, `benchmark/heldout_seal.json`, and
per-task `task.yaml` files):

- **FROZEN:** `configs/eval/baseline_phase6.yaml`,
  `configs/eval/phase8_context_policy.json`,
  `configs/eval/phase8_validation.yaml`,
  `configs/eval/phase8_validation_manifest.json` (v3),
  `configs/eval/phase8_validation_manifest_v3_1.json` (active),
  `benchmark/heldout_seal.json`.
- **DIAGNOSTIC-ONLY (hash-bound, Phase 6 evidence):**
  `configs/eval/phase6e_diagnostic_smoke.yaml`,
  `phase6g_diagnostic_smoke.yaml`, `phase6h_diagnostic_smoke.yaml`,
  `phase6i_diagnostic_smoke.yaml`, `phase6j_workspace_path_comparison.yaml`,
  `phase6k_workflow_procedure.yaml`, `phase6l_model_capacity_3b.yaml`.
- **HISTORICAL:** `configs/eval/phase7_rollout_capture_3b.yaml`.
- **SUPERSEDED:** `configs/eval/baseline.yaml` (successor:
  `configs/eval/baseline_phase6.yaml`, via its `supersedes_gaps_in` field);
  `configs/training/grpo_unsloth_a5000.yaml` (successor:
  `configs/training/grpo_nemo_rl_a5000.yaml`, trainer selection 2026-08-03).
- **CURRENT:** `configs/training/protocol_1p5b.yaml`,
  `configs/training/pilot_rollouts_1p5b.yaml`,
  `configs/training/grpo_nemo_rl_a5000.yaml` (plan; NeMo RL not installed),
  `configs/model_1p5b.yaml`, `configs/model_3b.yaml`,
  `benchmark/schema/task.schema.json`, all per-task `task.yaml` files.
- **UNCLASSIFIED:** `configs/model_7b_step1.yaml`,
  `configs/model_7b_step2.yaml` (7B work is out of scope; pinning is
  name-only — see §3).
- **HASH-BOUND governance:** `configs/security_allowlist.yaml`. Its entries
  suppress security findings only while the target file's SHA-256 matches
  exactly; there are no directory-wide or pattern exemptions.

## 2. Frozen configuration registry

Recorded at C9 implementation (pre-implementation baseline). Any change to
these files requires a new manifest/seal version and explicit
re-authorization; verify with
`uv run python scripts/phase8_cpu_preflight.py --verify`.

| File | SHA-256 |
|---|---|
| `configs/eval/baseline_phase6.yaml` | `6398f9117951169453945368c79253876552a6507bad63898fd8a9ae05824752` |
| `configs/eval/phase6e_diagnostic_smoke.yaml` | `67385a535f145498635f2af0af18e75939c68a7be31115639b5596235350da09` |
| `configs/eval/phase6g_diagnostic_smoke.yaml` | `6ca1fee75ea65eb6a43c6e9b591fac123d56b3a6c376b1ba651f3584fe4bd25f` |
| `configs/eval/phase6h_diagnostic_smoke.yaml` | `ae5f99ef130ea753b87516ac1f31209ca6111226e09fd7e09bcdeb3efb6fc77d` |
| `configs/eval/phase6i_diagnostic_smoke.yaml` | `13983a8e3dcdc17f8d92dcb5d0ff4ff359bfa4d883102a7dd2fce877a0a04dd7` |
| `configs/eval/phase6j_workspace_path_comparison.yaml` | `4ce6a4203b68a5adcd5e56faa2fce27b48ceee578f004b59fd8c2b7679f38c54` |
| `configs/eval/phase6k_workflow_procedure.yaml` | `169c989047084f6258dd865087ca95f7b8d1b877069ced6ff40dfc81a6014a07` |
| `configs/eval/phase6l_model_capacity_3b.yaml` | `74688543ef3524e0ac113eab58144042109096b949f65f6bd3443ffce5227608` |
| `configs/eval/phase7_rollout_capture_3b.yaml` | `02b49db3d30d6f86b98cabe3a3d59ee5a2b5a0cd02c7097ee5ad9220a403d188` |
| `configs/eval/phase8_context_policy.json` | `2745852b6d9e45d50641de572c35d863e32c671d8b4a2c74d9140949d631dba9` |
| `configs/eval/phase8_validation.yaml` | `54981e9d0acf5c83159bedf25009c40445c26b0d277bd97af85b7df0f9d50a0b` |
| `configs/eval/phase8_validation_manifest.json` (v3) | `329844caded432591affc5c2a48ea01a8061e2791bb9096b28e1b827b0715d34` |
| `configs/eval/phase8_validation_manifest_v3_1.json` (active) | `3059382a6d9f5bb1414fa7ae554401806e417dddaf96f0c66e298a1c68ce58a5` |
| `benchmark/heldout_seal.json` | `e9126c9497f43bb38359176c3d39c2ba2d4974fd2251c17da52fc332288d3c70` |
| `analysis/context_budget.py` (v1) | `f3e35744160912e15dea112777d37c9ebf04e172b99c265baa5f8d00ea5c8fd9` |
| `configs/security_allowlist.yaml` | `eb2213e6df629bbb8f360a1f89bd7950c3b2c1f7c336d7ff933615ca5af991f8` |

Note: `configs/eval/baseline.yaml` (SHA-256 at C9:
`64279084d8ef065abc9fc722804fa412f78fc42429d8dfa5586cb28a471c5141`)
is **not** hash-bound: it appears in neither Phase 8 manifest, not in
`configs/security_allowlist.yaml`, and not in `PROVENANCE_SOURCE_PATHS`.
It is nevertheless read by `analysis/tests/test_protocol_parity.py`,
`analysis/tests/test_sequence_length_mapping.py`, and listed as the
`baseline` arm in `scripts/run_manifest.py` (hashed at runtime only, with no
stored expected hash). Header-only status edits preserve its parsed YAML
semantics; value changes require separate authorization.

## 3. Model revision pinning requirements

- Model revisions in CURRENT configurations must be pinned to immutable
  commit SHAs, not mutable names or aliases.
- Currently pinned: the 3B revision
  `488639f1ff808d1d3d0ba301aef8c11461451ec5` (Phase 7/Phase 8 configs) and
  the `baseline_phase6.yaml` tokenizer snapshot
  `2e1fd397ee46e1388853d2af2c993145b0f1098a` (SHA-pinned, but the path is
  home-relative — see §4). NeMo RL source is pinned at
  `55296257c96d49cd95c7d77613cb0f36bd4a4dc7` in `docs/pinned_versions.md`;
  it is not vendored or installed.
- Name-only (tokenizer/served-alias) pinning remains in
  `configs/model_*.yaml` and the GRPO plan's `policy.model_name`. Remediating
  these is deferred (§8); do not silently "fix" them in a governance or
  formatting change.

## 4. Local path and endpoint injection policy

- New configurations must inject local paths via environment variables or
  CLI arguments, never hardcode absolute paths. Existing exemplars:
  `FYP_TEST_PYTHON` (`benchmark/tools/task_loader.py`),
  `SERVING_PYTHON` (`scripts/run_in_serving_env.py`), and `--config`
  (`scripts/collect_baseline_rollouts.py`).
- Absolute paths that remain in frozen configurations are grandfathered only
  through hash-bound `configs/security_allowlist.yaml` entries; the
  allowlist is never widened by pattern or directory.
- No non-allowlisted real endpoints may appear in tracked configuration.
  Historical documentation may name serving environments only as
  grandfathered, hash-bound entries.

## 5. Extends / overlay policy

- New evaluation variants must be overlays on an existing base via a
  top-level `extends:` key (e.g. all Phase 6/7 overlays extend
  `configs/eval/baseline_phase6.yaml`), not full copies. Resolution is
  performed by `scripts/materialise_eval_config.py`; the only eval YAML
  loader, `scripts/collect_baseline_rollouts.py`, does **not** resolve
  `extends:`, so overlays must be materialised before use.
- Frozen and Phase 6/7 overlay files must not be refactored into a new
  overlay scheme; their content is evidence.

## 6. Superseded configuration retention policy

- Superseded configurations are retained indefinitely with an explicit
  `SUPERSEDED` status header naming the successor. They are never deleted
  or rewritten; only a status header may be added, and only after
  confirming the file is not hash-bound (see §2 note on `baseline.yaml`).
- A superseded frozen manifest (e.g. v3) remains immutable; supersession
  is recorded by the active manifest pointer, not by editing the old file.

## 7. Configuration modification authorization rules

- FROZEN configurations, manifests, and seals: no modification without a
  new manifest/seal version and explicit re-authorization.
- CURRENT configurations: changes require an explicit ticket naming the
  file and the semantic change; comment-only status edits are the minimum
  change and still require verification (diff shows header only, plus
  `make check`, `make check-full`, and the Phase 8 CPU preflight).
- No configuration may be rewritten merely for stylistic consistency, and
  no configuration may be deleted or renamed as part of governance work.
- Loaders and production code are not modified under configuration
  governance; pinning, path, and training-refactoring work each need their
  own authorization.

## 8. Deferred technical debt and unresolved issues

Recorded, not implemented:

- Model revision pinning for `configs/model_1p5b.yaml` and
  `configs/model_3b.yaml` (including confirming their loader binding).
- 7B model configuration pinning (`model_7b_step1.yaml`,
  `model_7b_step2.yaml`) — requires a research ticket.
- NeMo RL model revision pinning in
  `configs/training/grpo_nemo_rl_a5000.yaml`.
- Local absolute-path migration in frozen configurations (blocked by
  immutability; requires new manifest versions).
- Training configuration refactoring and GPU-training dependency changes
  (P3; deferred until the Training Maturity Gate).
- Overlay refactoring of existing Phase 6/7 configurations.
- Known pre-existing anomaly: `Makefile` references
  `benchmark/tools/build_catalogue.py`, which does not exist.
