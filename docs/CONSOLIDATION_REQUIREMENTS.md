> **Status:** CURRENT — Consolidation requirements (FINAL/APPROVED). See [`docs/INDEX.md`](INDEX.md) for the authoritative index.

# Project Consolidation Requirements Document

**Project:** RL of Small Coding Agents with Verifiable Rewards
**Status:** FINAL / APPROVED — approved by the project owner (Gate 1). **Not an implementation authorization** beyond the separately authorized commit.
**Date:** 2026-12-24
**Sources:** Grilling decisions Q1–Q23 (all agreed) and the Master Project Roadmap P0–P6.
**Baseline inspected (read-only):** branch `phase8-astra-v3-integration`, HEAD `fdda74a`; one pre-existing uncommitted modification (`analysis/context_budget.py`) was present and must not be stashed, committed, replaced, or cleaned up until the explicit technical review in R1 (§10) is complete and its disposition is separately approved.

---

## 1. Purpose

Consolidate an existing, substantially working research codebase into a professional, agent-friendly engineering codebase, **without** rewriting it, disrupting active Phase 8 (P0) work, or altering research evidence. The result must be easy for multiple coding agents to understand, safe to change incrementally, reproducible, and able to support the P0–P6 research roadmap for the long term.

Consolidation improves understandability, reproducibility, validation, and governance. It does **not** produce new research results.

## 2. Authorization and scope boundaries

### 2.1 Currently authorized

- This document only: `docs/CONSOLIDATION_REQUIREMENTS.md`.
- Read-only repository inspection.

### 2.2 Explicitly NOT authorized until the owner approves this document and a separate implementation gate (§12) is opened

- Consolidation implementation of any kind, and creation of a consolidation branch.
- Any modification to source code, existing configurations, benchmark tasks/data, or research evidence/results.
- Installing dependencies; integrating MLflow, SWE-NeMoGym, Hermes, or Reward v3; starting new RL training or new GPU experiments.
- Committing or pushing changes.

### 2.3 Hard scope boundaries (Q14)

Out of scope for consolidation, in every case requiring a separate, explicitly approved research ticket:

- Producing new research results or running new GPU experiments.
- Unsealing, modifying, or expanding held-out data.
- 7B models or any new ML framework.
- Claiming GRPO training is production-ready (see §7).
- Modifying vendored `nemo-gym` source.
- Changing frozen Phase 8 evaluation logic, reward formulas, or verifier behaviour "incidentally".

### 2.4 Sequencing (Q11) — P0 precedes consolidation implementation

**No consolidation implementation before the P0 (Phase 8) milestone is completed and consolidation implementation is separately authorized.** Documentation-only work under §2.1 may proceed in parallel with P0; implementation may not.

Once both preconditions are met, consolidation implementation must proceed on a **dedicated branch**, in small incremental steps, each keeping the fast test layer (§5) green. No big-bang rewrite. The pre-existing uncommitted work is governed exclusively by the R1 technical review (§10), not by a generic "commit or stash" step.

## 3. Verified current-state facts (baseline for requirements)

Recorded read-only; these are facts, not aspirations:

- Top-level packages: `benchmark/`, `envs/`, `rewards/`, `analysis/`, `training/`, `scripts/` (installed as a package). Plus shims `resources_servers/` and `responses_api_agents/` that re-export `envs.coding_env`.
- Core dependencies are deliberately tiny and pure-Python (`pyyaml`, `jsonschema`, `numpy`); `uv.lock` locks 165 packages. `torch`, `transformers`, `peft`, `vllm`, `trl`, `nemo-rl`, `unsloth`, `deepspeed` are **absent** from the lockfile. `nemo-gym` is an optional POSIX-only extra.
- `Makefile` is CPU-only by design and has **no training target**. `make check` currently bundles `seal-check + validate + verify-gold + test + lint`.
- Phase 8 evaluation is provenance-bound: run manifests bind source-file SHA-256s, model revisions, seal metadata, seed scheme (`base_seed: 42`, `sha256_u32_v1`), reward/prompt/tool versions, and GPU authorization gates. Frozen configs include `configs/eval/baseline_phase6.yaml` (`FROZEN`) and `configs/eval/phase8_validation.yaml`.
- There is **no** `AGENTS.md`, no CI configuration, and no coverage gate. Documentation comprises `AGENT_BUILD_SPEC.md`, `HANDOFF.md`, `PROGRESS.md`, `VERIFICATION_REPORT.md`, and 37 files under `docs/`, including 8 ADRs in `docs/decisions/`.
- `results/` (raw Phase 8 pairs/traces) is largely git-ignored; `SOURCE_COMMIT.txt` records that distribution packages exclude weights, credentials, caches, eval outputs, and held-out contents.
- Python `>=3.12`; `make.ps1` provides Windows parity for CPU targets; gym/GPU paths are Linux-oriented.

## 4. Engineering requirements (Q1–Q23)

### 4.1 Frozen evidence is immutable (Q1)

Files bound by provenance hashes, seals, or frozen configs — including Phase 8 validation/manifest files and frozen eval configs — must not be moved, renamed, edited, or reformatted, even cosmetically, without creating a new provenance/manifest version and re-authorization. Consolidation may only add wrappers/indexes around them.

### 4.2 Training status honesty and maturity (Q2, Q22)

GRPO training is a **core research scope**, currently **FEASIBILITY-PROVEN, NOT PRODUCTION-READY**. It must not be described as aspirational/quarantined, and a complete RL training pipeline must never be claimed as finished. The Training Maturity Gate (§7) defines the evidence required to change this label.

### 4.3 CPU / GPU separation (Q3)

The CPU core (benchmark, env, rewards, analysis, CPU evaluation) must not import the GPU training stack (`torch`/`vllm`/`trl`/`nemo-rl`/`unsloth`). Training is a first-class module in its own optional GPU extra, communicating with the core only through explicit contracts (rollout adapter, reward interface, run manifests). Feasibility scripts are preserved as evidence but are not production entry points. `make check` (fast layer) must never require a GPU stack.

### 4.4 Layout stability (Q4)

Preserve existing top-level package names and import paths. No `src/` layout migration. Agent-friendliness is achieved through boundaries, indexes, and instruction files — not path changes.

### 4.5 Active vs historical scripts (Q5)

Current Phase 8 entry points remain maintained. Phase 4–7 diagnostic and one-off scripts become read-only archives: not deleted, not maintained, not in `make check`. New functionality goes through canonical entry points. Nothing that produced evidence may be deleted.

### 4.6 Reproducibility: manifest-bound runs (Q6)

A YAML config or seed alone does **not** count as reproducible. Every experiment must be declared by a versioned run manifest binding: code commit, model revision (SHA), dataset/seal hash, seed scheme, reward/prompt/tool versions, and config hash. Tracked configs must not hard-code local absolute paths (e.g. `/home/hermanyeung/models/...`); paths are injected via environment/CLI. GPU runs additionally require an authorization record, following the Phase 8 pattern. Manifest completeness must be verifiable in the fast test layer without a GPU.

### 4.7 Layered testing strategy (Q7) — core engineering decision

- **Fast layer** (`make check`): lint, unit tests, schema/seal/manifest validation, secret and absolute-path scans (§4.10), import-boundary lint (§4.12). CPU-only, no GPU, model, or network; deterministic; must pass on a fresh clone.
- **Slow / integration layer** (explicit opt-in only): full `verify-gold`, `smoke-gym`, GPU authorization gates.
- A fast check that is too heavy to run will be skipped by agents; slowness is a defect of the fast layer, not a reason to tolerate red builds.

### 4.8 Single agent instruction entry point (Q8) — core Agent Harness decision

A root `AGENTS.md` is the sole authoritative entry for agents: module map, layered commands, invariants (frozen evidence, CPU/GPU boundary, training status), and prohibitions. All other documents are linked references; `HANDOFF.md`/`PROGRESS.md` are explicitly ephemeral status snapshots, not specifications. On conflict, `AGENTS.md` and `docs/decisions/` (ADRs) prevail.

### 4.9 Verify-first, archive-first (Q9)

No code may be deleted without verified proof of: no importers, not frozen/seal-bound, not an evidence source, and fast-layer tests passing after removal. Default disposition for obsolete code is archive (separate commit, git history as fallback), never deletion inside a refactoring commit. Frozen-bound files are never deleted.

### 4.10 Research Data Governance Policy (Q10) — highest-priority policy

**Scope of the restriction.** The Git-tracking restriction applies **only to research evidence and experiment artifacts**: raw traces, rollouts, checkpoints/model weights, eval outputs, sandbox scratch, and held-out task contents. It does **not** restrict normal source code, tests, configurations, or documentation, which remain tracked in Git in the usual way (subject to §4.1 frozen-config immutability and §4.13 config governance). For evidence/experiment artifacts, Git tracks only manifests, hashes, aggregated summaries, and seal metadata.

- Raw traces, checkpoints, and eval outputs are never committed; they live locally or in external storage indexed by a hash registry.
- Held-out contents are never tracked; only seal metadata is.
- Evidence integrity rests on hashes + manifests + immutable writes, not on committing raw artifacts.

**Permissions and immutability — meaning.** "Immutable" is an operational, write-once property, not merely a file mode:

- A written evidence artifact is never edited, overwritten, or deleted in place. Corrections and revisions are new versioned artifacts, recorded as superseding the old one in the manifest; the superseded artifact and its hash remain preserved.
- Writers must refuse to overwrite an existing evidence path (including on resume); existing public traces must not be mutated.
- Permissions are an enforcement aid, applied to evidence artifacts only: private evidence files `0600` (owner read/write only) in `0700` directories; sealed/public evidence at least read-only (`0444` or equivalent) once written. Normal source code, tests, configurations, and documentation use ordinary Git-tracked permissions and are not subject to these modes.

### 4.11 Documentation governance: status labels + index (Q13)

No wholesale document rewrite. Every document carries a status label — `CURRENT / SUPERSEDED / HISTORICAL / DIAGNOSTIC-ONLY / NOT-EXECUTED` — and `AGENTS.md` links only to `CURRENT` documents plus ADRs. Historical phase reports stay in place, unmodified, as evidence. New decisions go to `docs/decisions/` as ADRs, not as new phase prose.

### 4.12 Module responsibility matrix and enforcement (Q12)

Consolidation must produce an explicit responsibility matrix (owner per concern; e.g. `benchmark/` owns task/seal truth, `envs/` owns sandbox/tools, `rewards/` must not import `envs`/`training`, `analysis/` reads traces and never mutates the benchmark, `scripts/` is thin CLI only, `training/` accesses the core only via contracts) and enforce it with a lightweight import-boundary lint inside the fast layer. Document-only boundaries do not count.

### 4.13 Configuration governance (Q16) — Research Configuration Policy

Frozen configs are never edited. New configs use `extends` overlays, never full-file copies. Models are pinned by revision SHA, not name alone. Local paths are parameterised (env/CLI). Superseded configs (e.g. `baseline.yaml` superseded by `baseline_phase6.yaml`) are labelled `SUPERSEDED`, not deleted.

### 4.14 Fast-check security gate (Q17)

Zero secrets, zero real absolute paths, and zero real (non-allowlisted) endpoints in tracked files, enforced by an automated scan in the fast layer. Examples (`.env.example`, `env.example.yaml`) remain placeholders only.

**Allowlist and false-positive handling.** The scan must ship with an explicit, versioned allowlist — not a blanket exemption — for legitimate public/test values, initially covering at least:

- Loopback/local-service defaults: `localhost`, `127.0.0.1` (e.g. local model-server base URLs).
- Documentation placeholders: `example.com`, `api.example.com`, `https://api.example.com`, `gpt-4.1-2025-04-14`-style placeholder model names, and `.example` / `*.example` hosts.
- Public, non-secret identifiers: HuggingFace model IDs/revisions, public documentation URLs, and synthetic credentials used only in tests/fixtures (e.g. `test-token`, `dummy-key`).

Every allowlist entry must be narrow (specific file/pattern, with a recorded reason) and reviewed at each gate. A scan hit is triaged as a true positive (remove/replace the secret or path) or a false positive (add a narrow allowlist entry with justification); the scan itself is never disabled, directory-wide exemptions are forbidden, and a value resembling a real credential or a real production endpoint is a true positive even if it resembles an allowlisted pattern.

### 4.15 Dependency governance (Q18)

Core stays tiny and pure-Python. Every new dependency requires classification (core / dev / gym / gpu-training extra) and an ADR, and enters only via `uv` + `uv.lock`. No ad-hoc `pip install`. Vendored `nemo-gym` is never modified.

### 4.16 Benchmark and dataset governance (Q19)

`task.yaml` is the source of truth. Task content, gold patches, and hidden tests are never hand-edited: gold patches are regenerated only via `make gold-patches` + `verify-gold`; new tasks only via `make new-task` scaffold; sealed held-out tasks are immutable, and any change requires re-sealing and re-validation. Consolidation may improve schema, tooling, and indexes — never task content.

### 4.17 Multi-Agent Collaboration Protocol (Q20)

One branch per task; no shared dirty working trees; no direct pushes to the main branch. `HANDOFF.md` is overwritten as an ephemeral snapshot (date + commit + unfinished items). Decisions go only to ADRs. Uncommitted work is never a deliverable.

### 4.18 Cross-Platform Compatibility Policy (Q23)

Windows guarantees the CPU fast layer (`make.ps1` parity). Linux guarantees gym and GPU gates. Windows gym/GPU support is not guaranteed. New targets must consider both; "works on the author's machine" is not acceptance.

## 5. Acceptance criteria for consolidation itself (Q15)

Consolidation is complete only when **all** of the following are demonstrably true:

1. Fresh clone passes `make install` + fast `make check` (and `make.ps1` equivalent on Windows).
2. All frozen/seal/manifest hashes are unchanged, except through a new version plus authorization.
3. A new agent, reading only `AGENTS.md`, can locate: how to run evaluation, validate a task, add/change a reward, and check training status.
4. Module-boundary import lint passes in the fast layer.
5. Every de-duplication item carries verify evidence or an archive location.
6. `training/` status is honestly labelled FEASIBILITY-PROVEN, NOT PRODUCTION-READY (or upgraded only via §7).
7. Every document carries a status label and the `AGENTS.md` index resolves.
8. No tracked file contains a secret, real absolute path, or non-allowlisted real endpoint (§4.14).
9. **No unintended change to active P0 evaluation behaviour:** P0 entry points, frozen configs, manifests, reward/verifier definitions, and evaluation protocols are byte-for-byte unchanged (hash-verified) or, where a change was separately authorized, re-validated under §4.1/§4.6 and recorded; the P0-relevant fast-layer tests and CPU preflight pass unchanged.

## 6. Long-term research roadmap (P0–P6)

Planning context only. This roadmap authorizes **no** implementation of P1–P6. Each stage requires its own approval gate after this document is approved.

| Stage | Mission | Status | Depends on | Consolidation support required |
|---|---|---|---|---|
| P0 Phase 8 | Fix Base vs LoRA evaluation | IN PROGRESS | — | Do not disrupt; frozen-evidence, manifest, authorization, and layered-test rules protect it |
| P1 SWE-NeMoGym | Integrate NVIDIA-recommended coding tasks | PLANNED | P0 milestone understood; §4.16 | Task provenance, source-of-truth, gold-patch/verify, hidden-test isolation, held-out sealing, reproducible task manifests |
| P2 Reward v3 | Improve multi-component verifiable rewards | PLANNED | P1 task set stable (or explicitly decoupled) | Versioned reward specification, component definitions, verification rules, regression tests; never silently replace reward_v1 or rewrite historical results |
| P3 RL Training | Controlled multi-step GRPO + LoRA | PLANNED | P2 reward version frozen for the run | GPU-extra isolation (§4.3), manifest-bound runs (§4.6), Training Maturity Gate (§7) |
| P4 Evaluation | Compare Base vs RL-trained model | PLANNED | P3 checkpoint with provenance | Controlled comparison protocol (§6.4), paired evaluation, statistical reporting |
| P5 MLflow | Experiment tracking, reproducibility, project visualization | PLANNED | P0 onward: capture provenance from P0 even before full integration | Optional (non-core) tracking extra; provenance schema (§6.5); visualization evaluated separately |
| P6 Hermes Agent | Alternative agent harness as controlled comparison | PLANNED | P4 protocol frozen | Harness abstraction behind the existing env interface; NeMo Gym path must remain stable |

### 6.1 P0 — immediate priority

Preserve ongoing Phase 8 Base vs LoRA work. Consolidation documentation may proceed in parallel; **consolidation implementation is prohibited until the P0 milestone is completed and implementation is separately authorized** (§2.4, §9 Gate 1). Unnecessary restructuring of P0 paths is prohibited by Q1/Q4.

### 6.2 P1 — benchmark integrity

SWE-NeMoGym integration must preserve existing benchmark provenance, task source-of-truth rules, gold-patch generation/verification, hidden-test isolation, held-out sealing/immutability, and reproducible task manifests (§4.16).

### 6.3 P2 — Reward v3

Requires an explicit versioned specification: component definitions, verification rules, and regression tests. Historical reward versions and experiment results remain untouched.

### 6.4 P4 — scientifically valid comparison

Base vs RL-trained comparisons must hold fixed: evaluation tasks, model architecture and relevant inference settings, reward/verifier definitions, evaluation protocol, and metrics/statistical reporting. Report measurable results; do not claim improvement without evidence. Respect the held-out protocol.

### 6.5 P5 — MLflow and visualization

Design an experiment-tracking architecture covering: experiment/run IDs, model and checkpoint provenance, dataset/benchmark manifest hashes, reward version and configuration, hyperparameters, training and evaluation metrics, artifact references, and reproducibility information. MLflow must **not** become a mandatory CPU-core dependency. Provenance capture starts at P0, even if full MLflow integration lands later. Experiment tracking and project visualization are separate concerns: visualization requirements must be identified and tools evaluated independently — do not assume MLflow's UI satisfies them.

### 6.6 P6 — Hermes Agent

Hermes is an alternative agent harness and a controlled comparison, not a replacement. When comparing harnesses, hold fixed: model, benchmark tasks, reward, verifier, and evaluation protocol — the harness is the primary independent variable. Hermes integration must not destabilize the existing NeMo Gym execution path.

## 7. Training Maturity Gate (Q22) — formal acceptance policy for P3

`FEASIBILITY-PROVEN, NOT PRODUCTION-READY` may only be upgraded when **all** of the following evidence exists:

- Stable multi-step GRPO updates (not a 2-step smoke).
- Checkpoint save **and** resume, demonstrated.
- Manifest-bound reproducible runs (§4.6), including training and evaluation provenance.
- Paired evaluation with measurable, reported results (§6.4).
- GPU authorization workflow successfully rehearsed end-to-end.

Until then the label is retained in `AGENTS.md`, `training/`, and all status documents.

## 8. Architecture requirements for future integrations

- **Stable seams, no speculation:** define only the seams P1–P6 actually need (task import pipeline, versioned reward registry, harness interface over `envs/`, provenance/manifest schema, optional tracking extra). Do not build speculative infrastructure for hypothetical stages; implement incrementally and evidence-driven.
- **Reward versioning:** rewards are addressable by version; `reward_v1`/`reward_v2`/`reward_v3` coexist immutably, selected by manifest.
- **Harness interface:** agent harnesses (NeMo Gym today, Hermes later) sit behind one interface; swapping harnesses must not change tasks, rewards, verifiers, or protocols.
- **Tracking as an extra:** provenance capture is core (manifests/hashes); MLflow is an optional consumer of that provenance, never a core dependency.
- **CPU/GPU separation persists** through P3/P4: training and evaluation entry points declare their layer explicitly.

## 9. Dependencies and milestone gates

1. **Gate 0 — this document:** owner approves it. No implementation before this gate.
2. **P0 milestone (prerequisite, not a consolidation gate):** Phase 8 evaluation completed under frozen rules. Consolidation implementation must not start, and must not block, before this milestone.
3. **Gate 1 — pre-implementation:** P0 milestone completed **and** consolidation implementation separately authorized; R1 (§10) technical review complete with an approved disposition; dedicated consolidation branch created; P0 impact assessed.
4. **Gate 2 — foundation:** `AGENTS.md`, layered `make check`, security/import scans, module matrix in place, fast layer green on fresh clone (CPU + Windows parity).
5. **Gate 3 — cleanup:** de-duplication/archive items verified per §4.9; docs labelled and indexed.
6. **Gate 4 — consolidation acceptance:** all §5 criteria demonstrated; owner signs off.
7. **P1 gate:** task-import provenance + re-validation evidence before any new task enters the benchmark.
8. **P2 gate:** versioned Reward v3 specification + regression tests before any training run uses it.
9. **P3 gate:** Training Maturity Gate (§7) before "production-ready" language is used.
10. **P4 gate:** controlled protocol frozen (§6.4) before comparative claims.
11. **P5 gate:** provenance schema frozen from P0; MLflow integration only as an optional extra.
12. **P6 gate:** harness-comparison protocol frozen before Hermes results are reported.

## 10. Risks and unresolved technical assumptions

| # | Risk / assumption | Impact | Mitigation / decision needed |
|---|---|---|---|
| R1 | Uncommitted `analysis/context_budget.py` (local v2) vs tracked `phase8_context_policy.json` (v1) drift | Silent divergence from frozen Phase 8 behaviour | **Explicit technical review required before any stash, commit, replacement, or cleanup.** The review must compare, line by line: the local v2 code vs the tracked v1 policy (version fields, budget/compaction behaviour, defaults, and tests); whether any P0 run already used v2; and whether the disposition is (a) promote v2 via a new, separately authorized policy version, (b) revert the local change, or (c) another recorded option. The review and its approved disposition must be recorded (ADR or review note) before Gate 1. Until then the local change is preserved exactly as-is — no stash, commit, overwrite, or deletion — and both versions' evidence (diff, hashes, any runs they produced) is retained. Consolidation must never mask this drift. |
| R2 | GPU/training stack versions (`torch`, `vllm`, `trl`, `nemo-rl`, `unsloth`) are entirely unpinned and uninstalled in the core lockfile | P3 reproducibility cannot be asserted today | Pin via a gpu-training extra + ADR at P3 planning; do not guess versions now |
| R3 | No CI exists; `make check` currently includes slow `verify-gold` | Fast-layer discipline may decay | Gate 2 must introduce CI or an equivalent automated fresh-clone check |
| R4 | `make.ps1` parity is asserted but unverified | Windows fast-layer acceptance may fail | Verify parity at Gate 2 |
| R5 | Statistical reporting method for P4 (paired tests, CIs, multiple comparisons) is undefined | Comparative claims could be invalid | Decide and document before P4; keep protocol fixed thereafter |
| R6 | MLflow backend/storage and visualization tool are undecided | P5 could become a core dependency by default | §6.5 separation rule; decide at P5 planning, not now |
| R7 | SWE-NeMoGym task provenance, licensing, and hidden-test handling are unassessed | P1 could break benchmark integrity/sealing | Provenance review + Gate 7 before import |
| R8 | Hermes harness API/compatibility with the existing `envs/` interface is unknown | P6 could destabilize the NeMo Gym path | Interface-first design (§8); NeMo Gym path remains default |
| R9 | GPU availability (A5000) and authorization workflow are external dependencies | P3/P4 scheduling risk | Authorization rehearsal is part of §7; do not assume hardware access |
| R10 | Documentation status labels may drift from reality | Agents may trust stale docs | Owner/agent review at each gate; `AGENTS.md` index is the checkable surface |
| R11 | `scripts/` as an installed package is an unusual import surface | Future restructuring temptation / collisions | Preserve per Q4; only thin-CLI discipline (§4.12) is imposed |
| R12 | Held-out set size/coverage vs P1 task influx | Sealed split may not remain representative | Re-assess sealing policy at P1 gate; never unseal retrospectively |

## 11. Traceability

Q1→§4.1, Q2→§4.2/§7, Q3→§4.3, Q4→§4.4, Q5→§4.5, Q6→§4.6, Q7→§4.7, Q8→§4.8, Q9→§4.9, Q10→§4.10, Q11→§2.4, Q12→§4.12, Q13→§4.11, Q14→§2.3, Q15→§5, Q16→§4.13, Q17→§4.14, Q18→§4.15, Q19→§4.16, Q20→§4.17, Q21→§2/§12, Q22→§7, Q23→§4.18. P0→§6.1, P1→§6.2, P2→§6.3, P3→§6/§7, P4→§6.4, P5→§6.5, P6→§6.6.

## 12. Next step — Implementation Gate

No consolidation implementation, branch, or commit may begin until the project owner explicitly approves this document as final. Approval of this document authorizes planning of Gate 1 only; each subsequent gate (§9) requires its own explicit authorization.
