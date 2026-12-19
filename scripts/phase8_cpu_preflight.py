#!/usr/bin/env python
"""CPU-only Phase 8A manifest generation and preflight."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.phase8_evaluation import (  # noqa: E402
    BASE_MODEL_NAME,
    BASE_MODEL_REVISION,
    PHASE7_MANIFEST_RELATIVE,
    PHASE8_CONTEXT_POLICY_RELATIVE,
    PHASE8_CONTEXT_POLICY_VERSION,
    PHASE8_RUN_ID,
    Phase8ProtocolError,
    build_seed_schedule,
    build_train_validation_allowlist,
    deny_heldout,
    phase8_arms,
    sha256_file,
    sha256_tree,
    verify_phase7_artifacts,
)
from analysis.sampling_seeds import assert_unique_seeds  # noqa: E402

CONFIG_PATH = REPO_ROOT / "configs" / "eval" / "phase8_validation.yaml"
MANIFEST_PATH = REPO_ROOT / "configs" / "eval" / "phase8_validation_manifest.json"
CONTEXT_POLICY_PATH = REPO_ROOT / PHASE8_CONTEXT_POLICY_RELATIVE
PROVENANCE_SOURCE_PATHS = (
    "analysis/context_budget.py",
    "analysis/phase8_evaluation.py",
    "analysis/sampling_seeds.py",
    "analysis/trace.py",
    "analysis/trace_schema.json",
    "benchmark/tools/task_loader.py",
    "configs/eval/baseline_phase6.yaml",
    "configs/eval/phase8_context_policy.json",
    "configs/eval/phase8_validation.yaml",
    "envs/coding_env/sandbox.py",
    "envs/coding_env/session.py",
    "envs/coding_env/tools.py",
    "envs/coding_env/verifier.py",
    "rewards/compose.py",
    "scripts/check_heldout_seal.py",
    "scripts/collect_baseline_rollouts.py",
    "scripts/evaluate_phase8.py",
    "scripts/phase8_cpu_preflight.py",
    "training/vllm_adapter.py",
)


def _context_policy_record() -> dict[str, Any]:
    try:
        policy = json.loads(CONTEXT_POLICY_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise Phase8ProtocolError(f"cannot read frozen Phase 8 context policy: {exc}") from exc
    expected = {
        "version": PHASE8_CONTEXT_POLICY_VERSION,
        "renderer": {
            "implementation": "vllm_0_6_1_parse_chat_messages_hf_template",
            "generation_input": "preflight_token_ids_passed_to_llm_generate",
        },
        "max_model_len": 8192,
        "reserved_completion_tokens": 1024,
        "safety_margin_tokens": 64,
        "observation_char_cap": 2000,
        "minimum_char_cap": 200,
        "recent_complete_tool_call_reply_pairs": 4,
        "older_pair_compaction": "deterministic_structured_record_v1",
        "tool_arguments": "never_truncate_json",
        "private_evidence_mode": "0600_immutable_per_attempt",
    }
    if policy != expected:
        raise Phase8ProtocolError("Phase 8 context-policy settings differ from the approved amendment")
    return {
        "version": PHASE8_CONTEXT_POLICY_VERSION,
        "path": PHASE8_CONTEXT_POLICY_RELATIVE,
        "sha256": sha256_file(CONTEXT_POLICY_PATH),
        "settings": policy,
    }


def _git_output(*args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise Phase8ProtocolError(proc.stderr.strip() or f"git {' '.join(args)} failed")
    return proc.stdout.strip()


def _implementation_provenance() -> dict[str, Any]:
    return {
        "scheme": "phase8_source_files_sha256_v1",
        "implementation_base_commit": _git_output("rev-parse", "HEAD"),
        "implementation_sources_sha256": {path: sha256_file(REPO_ROOT / path) for path in PROVENANCE_SOURCE_PATHS},
    }


def _verify_implementation_provenance(provenance: Any) -> None:
    if (
        not isinstance(provenance, dict)
        or provenance.get("scheme") != "phase8_source_files_sha256_v1"
        or not isinstance(provenance.get("implementation_base_commit"), str)
        or re.fullmatch(r"[0-9a-f]{40}", provenance["implementation_base_commit"]) is None
    ):
        raise Phase8ProtocolError("Phase 8 implementation provenance is missing or malformed")
    try:
        _git_output("merge-base", "--is-ancestor", provenance["implementation_base_commit"], "HEAD")
    except Phase8ProtocolError as exc:
        raise Phase8ProtocolError("manifest implementation base commit is not an ancestor of current HEAD") from exc
    expected_sources = {path: sha256_file(REPO_ROOT / path) for path in PROVENANCE_SOURCE_PATHS}
    if provenance.get("implementation_sources_sha256") != expected_sources:
        raise Phase8ProtocolError("Phase 8 implementation source SHA-256 provenance mismatch")


def _verify_execution_policy_config() -> dict[str, Any]:
    try:
        config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise Phase8ProtocolError(f"cannot read Phase 8 execution policy config: {exc}") from exc
    expected = {
        "cpu_preflight_no_model_load": True,
        "gpu_inference_policy": "gpu0_only_after_explicit_authorization",
        "gpu_training_allowed": False,
        "no_seven_b": True,
        "heldout_path_denial": True,
        "fresh_sandbox_per_rollout": True,
    }
    if not isinstance(config, dict) or config.get("guards") != expected:
        raise Phase8ProtocolError("Phase 8 GPU/preflight policy config is incomplete or ambiguous")
    return expected


def _task_hashes(task_ids: list[str]) -> dict[str, str]:
    result = {}
    for task_id in task_ids:
        task_yaml = REPO_ROOT / "benchmark" / "tasks" / "train" / task_id / "task.yaml"
        if not task_yaml.is_file():
            raise Phase8ProtocolError(f"missing allowlisted task YAML: {task_yaml}")
        result[task_id] = sha256_file(task_yaml)
    return result


def build_manifest() -> dict[str, Any]:
    artifacts = verify_phase7_artifacts(REPO_ROOT)
    allowlist, benchmark_hash = build_train_validation_allowlist(REPO_ROOT)
    deny_heldout(allowlist, REPO_ROOT)
    arms = phase8_arms(REPO_ROOT)
    if set(arms) != {"base_3b", "phase7_lora_3b"}:
        raise Phase8ProtocolError("Phase 8 arm set mismatch")
    if arms["base_3b"].model_name != BASE_MODEL_NAME:
        raise Phase8ProtocolError("base arm model mismatch")
    if arms["base_3b"].model_revision != BASE_MODEL_REVISION:
        raise Phase8ProtocolError("base arm revision mismatch")
    if arms["phase7_lora_3b"].adapter_sha256 != artifacts["checkpoint_sha256"]:
        raise Phase8ProtocolError("LoRA arm adapter hash mismatch")

    base_snapshot = Path("/home/hermanyeung/models/qwen2.5-coder-3b-phase7")
    if not base_snapshot.is_dir():
        raise Phase8ProtocolError(f"pinned local base model snapshot missing: {base_snapshot}")
    base_snapshot_sha256 = sha256_tree(base_snapshot)
    base_snapshot_files = [child for child in base_snapshot.rglob("*") if child.is_file()]
    base_snapshot_bytes = sum(child.stat().st_size for child in base_snapshot_files)

    seed_schedule = build_seed_schedule(allowlist, base_seed=42, rollouts_per_task=8)
    plan_payload = "|".join(
        f"{entry['task_id']}:{entry['rollout_index']}:{entry['sampling_seed']}" for entry in seed_schedule
    )
    seed_plan_hash = hashlib.sha256(plan_payload.encode("utf-8")).hexdigest()

    task_hashes = _task_hashes(allowlist)
    return {
        "manifest_kind": "phase8_train_only_validation_v3",
        "manifest_version": 3,
        "run_id": PHASE8_RUN_ID,
        "created_utc": "2026-12-19T13:31:50Z",
        "provenance": _implementation_provenance(),
        "config": {
            "path": "configs/eval/phase8_validation.yaml",
            "sha256": sha256_file(CONFIG_PATH),
        },
        "task_split": "train",
        "heldout_enabled": False,
        "training_tasks_excluded": artifacts["training_task_ids"],
        "task_ids": allowlist,
        "task_yaml_sha256": task_hashes,
        "benchmark_train_allowlist_sha256": benchmark_hash,
        "base_model": {
            "name": BASE_MODEL_NAME,
            "revision": BASE_MODEL_REVISION,
            "local_path": str(base_snapshot),
            "dtype": "bfloat16",
            "load_in_4bit": False,
            "sha256": base_snapshot_sha256,
            "file_count": len(base_snapshot_files),
            "total_bytes": base_snapshot_bytes,
        },
        "adapter": {
            "checkpoint_id": "phase7-one-step-lora",
            "path": "results/phase7/phase7_grpo_feasibility_20261219_training_step2/checkpoint",
            "sha256": artifacts["checkpoint_sha256"],
            "merge": False,
            "resume_training": False,
            "optimizer_state": False,
        },
        "phase7_input_manifest": {
            "path": PHASE7_MANIFEST_RELATIVE,
            "sha256": artifacts["manifest_sha256"],
        },
        "prompt": {
            "version": "baseline_phase6_v1",
            "sha256": sha256_file(REPO_ROOT / "configs" / "eval" / "baseline_phase6.yaml"),
        },
        "tools": {
            "version": "coding_env_tools_v3",
            "source": "envs/coding_env/tools.py",
            "sha256": sha256_file(REPO_ROOT / "envs" / "coding_env" / "tools.py"),
        },
        "verifier": {
            "entrypoint": "envs.coding_env.verifier.verify_sandbox",
            "source": "envs/coding_env/verifier.py",
            "sha256": sha256_file(REPO_ROOT / "envs" / "coding_env" / "verifier.py"),
        },
        "reward": {
            "live": "reward_v1",
            "analysed": "reward_v2",
            "source": "rewards/compose.py",
            "sha256": sha256_file(REPO_ROOT / "rewards" / "compose.py"),
        },
        "sampling": {
            "temperature": 1.0,
            "top_p": 1.0,
            "base_seed": 42,
            "seed_policy": "per_rollout",
            "seed_derivation": "sha256_u32_v1",
            "rollouts_per_task": 8,
            "seed_plan_sha256": seed_plan_hash,
        },
        "context_policy": _context_policy_record(),
        "arms": {
            "base_3b": {
                "model": BASE_MODEL_NAME,
                "revision": BASE_MODEL_REVISION,
                "adapter": None,
            },
            "phase7_lora_3b": {
                "model": BASE_MODEL_NAME,
                "revision": BASE_MODEL_REVISION,
                "adapter": "results/phase7/phase7_grpo_feasibility_20261219_training_step2/checkpoint",
            },
        },
        "guards": _verify_execution_policy_config(),
        "seed_schedule": seed_schedule,
    }


def verify_manifest(manifest: dict[str, Any]) -> None:
    if (
        manifest.get("manifest_kind") != "phase8_train_only_validation_v3"
        or manifest.get("manifest_version") != 3
        or manifest.get("run_id") != PHASE8_RUN_ID
    ):
        raise Phase8ProtocolError("Phase 8 v3 requires a fresh v3 validation manifest; v2 evidence is not admissible")
    _verify_implementation_provenance(manifest.get("provenance"))
    if manifest.get("task_split") != "train" or manifest.get("heldout_enabled") is not False:
        raise Phase8ProtocolError("validation manifest is not train-only")
    task_ids = manifest.get("task_ids")
    if not isinstance(task_ids, list) or len(task_ids) != 25:
        raise Phase8ProtocolError("Phase 8 validation manifest must contain 25 train-only tasks")
    deny_heldout(task_ids, REPO_ROOT)
    expected_task_ids, expected_allowlist_hash = build_train_validation_allowlist(REPO_ROOT)
    if task_ids != expected_task_ids:
        raise Phase8ProtocolError("validation task list differs from the frozen train-only allowlist")
    if manifest.get("benchmark_train_allowlist_sha256") != expected_allowlist_hash:
        raise Phase8ProtocolError("validation allowlist digest mismatch")
    excluded = set(manifest.get("training_tasks_excluded", []))
    if excluded & set(task_ids):
        raise Phase8ProtocolError("a Phase 7 training task remains in the validation allowlist")
    current_task_hashes = _task_hashes(task_ids)
    if current_task_hashes != manifest.get("task_yaml_sha256"):
        raise Phase8ProtocolError("validation task YAML hashes mismatch")
    if manifest.get("base_model", {}).get("name") != BASE_MODEL_NAME:
        raise Phase8ProtocolError("1.5B or wrong base model is not permitted")
    if "1.5B" in json.dumps(manifest) or "7B" in json.dumps(manifest):
        raise Phase8ProtocolError("1.5B/7B model reference denied")
    config_record = manifest.get("config", {})
    if config_record.get("sha256") != sha256_file(REPO_ROOT / str(config_record.get("path", ""))):
        raise Phase8ProtocolError("Phase 8 config hash mismatch")
    if manifest.get("context_policy") != _context_policy_record():
        raise Phase8ProtocolError("Phase 8 structured context policy identity/hash mismatch")
    artifacts = verify_phase7_artifacts(REPO_ROOT)
    if manifest.get("adapter", {}).get("sha256") != artifacts["checkpoint_sha256"]:
        raise Phase8ProtocolError("Phase 8 adapter hash mismatch")
    if manifest.get("phase7_input_manifest", {}).get("sha256") != artifacts["manifest_sha256"]:
        raise Phase8ProtocolError("Phase 7 input manifest hash mismatch")
    base_record = manifest.get("base_model", {})
    base_path = Path(str(base_record.get("local_path", "")))
    if not base_path.is_dir():
        raise Phase8ProtocolError("pinned 3B base snapshot missing")
    if base_record.get("sha256") != sha256_tree(base_path):
        raise Phase8ProtocolError("pinned 3B base snapshot SHA-256 mismatch")
    if (
        base_record.get("revision") != BASE_MODEL_REVISION
        or base_record.get("dtype") != "bfloat16"
        or base_record.get("load_in_4bit") is not False
    ):
        raise Phase8ProtocolError("base model revision/dtype/quantization differs from the frozen protocol")

    frozen_sampling = manifest.get("sampling", {})
    if (
        frozen_sampling.get("temperature") != 1.0
        or frozen_sampling.get("top_p") != 1.0
        or frozen_sampling.get("base_seed") != 42
        or frozen_sampling.get("seed_policy") != "per_rollout"
        or frozen_sampling.get("seed_derivation") != "sha256_u32_v1"
        or frozen_sampling.get("rollouts_per_task") != 8
    ):
        raise Phase8ProtocolError("sampling settings differ from the frozen Phase 8 protocol")
    expected_schedule = build_seed_schedule(task_ids, base_seed=42, rollouts_per_task=8)
    assert_unique_seeds(expected_schedule)
    if manifest.get("seed_schedule") != expected_schedule:
        raise Phase8ProtocolError("frozen Phase 8 seed schedule mismatch")
    schedule_text = "|".join(
        f"{entry['task_id']}:{entry['rollout_index']}:{entry['sampling_seed']}" for entry in expected_schedule
    )
    schedule_hash = hashlib.sha256(schedule_text.encode("utf-8")).hexdigest()
    if frozen_sampling.get("seed_plan_sha256") != schedule_hash:
        raise Phase8ProtocolError("frozen Phase 8 seed-plan hash mismatch")

    source_hashes = (
        ("prompt", "sha256", REPO_ROOT / "configs/eval/baseline_phase6.yaml"),
        ("tools", "sha256", REPO_ROOT / "envs/coding_env/tools.py"),
        ("verifier", "sha256", REPO_ROOT / "envs/coding_env/verifier.py"),
        ("reward", "sha256", REPO_ROOT / "rewards/compose.py"),
    )
    for section, key, path in source_hashes:
        if manifest.get(section, {}).get(key) != sha256_file(path):
            raise Phase8ProtocolError(f"frozen {section} source hash mismatch")
    arms = manifest.get("arms", {})
    if set(arms) != {"base_3b", "phase7_lora_3b"}:
        raise Phase8ProtocolError("frozen evaluator arm set mismatch")
    for arm in arms.values():
        if arm.get("model") != BASE_MODEL_NAME or arm.get("revision") != BASE_MODEL_REVISION:
            raise Phase8ProtocolError("evaluator arm model identity/revision mismatch")
    if arms["base_3b"].get("adapter") is not None:
        raise Phase8ProtocolError("base_3b must not load a LoRA adapter")
    if arms["phase7_lora_3b"].get("adapter") != manifest.get("adapter", {}).get("path"):
        raise Phase8ProtocolError("LoRA arm path mismatch")
    if manifest.get("adapter", {}).get("merge") is not False:
        raise Phase8ProtocolError("Phase 8 treatment must use the unmerged frozen adapter")
    adapter_record = manifest.get("adapter", {})
    if (
        adapter_record.get("checkpoint_id") != "phase7-one-step-lora"
        or adapter_record.get("resume_training") is not False
        or adapter_record.get("optimizer_state") is not False
    ):
        raise Phase8ProtocolError("Phase 8 adapter must remain the frozen inference-only checkpoint")
    if manifest.get("guards") != _verify_execution_policy_config():
        raise Phase8ProtocolError("Phase 8 frozen GPU/preflight guard set is incomplete or changed")


def heldout_seal_ok() -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "check_heldout_seal.py")],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise Phase8ProtocolError(proc.stdout + proc.stderr)


def _require_cpu_only() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, ""):
        raise Phase8ProtocolError("Phase 8A is CPU-only; CUDA_VISIBLE_DEVICES must be unset or empty")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write-manifest", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--require-clean-git", action="store_true")
    parser.add_argument("--compute-base-snapshot-hash", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    _require_cpu_only()
    if args.write_manifest:
        manifest = build_manifest()
        verify_manifest(manifest)
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {MANIFEST_PATH.relative_to(REPO_ROOT)}")
    elif args.verify:
        if not MANIFEST_PATH.is_file():
            raise SystemExit(f"missing validation manifest: {MANIFEST_PATH}")
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        verify_manifest(manifest)
    else:
        raise SystemExit("choose --write-manifest or --verify")

    verify_phase7_artifacts(REPO_ROOT)
    heldout_seal_ok()
    if args.require_clean_git:
        if _git_output("status", "--porcelain"):
            raise SystemExit("Git working tree is not clean")
    if args.compute_base_snapshot_hash:
        base = Path("/home/hermanyeung/models/qwen2.5-coder-3b-phase7")
        print(f"base snapshot sha256: {sha256_tree(base)}")
    print("Phase 8A CPU preflight passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
