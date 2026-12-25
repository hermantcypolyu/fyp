#!/usr/bin/env python
"""CPU-only Phase 8A manifest generation and preflight."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
from pathlib import Path, PurePosixPath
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
MANIFEST_PATH = REPO_ROOT / "configs" / "eval" / "phase8_validation_manifest_v3_1.json"
CONTEXT_POLICY_PATH = REPO_ROOT / PHASE8_CONTEXT_POLICY_RELATIVE
PROVENANCE_SOURCE_PATHS = (
    "analysis/context_budget.py",
    "analysis/phase8_evaluation.py",
    "analysis/sampling_seeds.py",
    "analysis/trace.py",
    "analysis/trace_schema.json",
    "analysis/trace_schema_v2.json",
    "analysis/versions.py",
    "benchmark/schema/task.schema.json",
    "benchmark/tools/globs.py",
    "benchmark/tools/patch_utils.py",
    "benchmark/tools/task_loader.py",
    "configs/eval/baseline_phase6.yaml",
    "configs/eval/phase8_context_policy.json",
    "configs/eval/phase8_validation.yaml",
    "envs/coding_env/docker_sandbox.py",
    "envs/coding_env/limits.py",
    "envs/coding_env/sandbox.py",
    "envs/coding_env/session.py",
    "envs/coding_env/swe_gym_session.py",
    "envs/coding_env/swe_gym_verifier.py",
    "envs/coding_env/tools.py",
    "envs/coding_env/verifier.py",
    "pyproject.toml",
    "rewards/compose.py",
    "scripts/check_heldout_seal.py",
    "scripts/collect_baseline_rollouts.py",
    "scripts/evaluate_phase8.py",
    "scripts/phase8_cpu_preflight.py",
    "scripts/phase8_gpu0_smoke.py",
    "scripts/issue_phase8_user_authorization.py",
    "scripts/verify_swe_gym_pilot.py",
    "training/vllm_adapter.py",
    "uv.lock",
)
EVALUATION_INPUT_SCHEME = "phase8_task_trees_and_runtime_files_sha256_v1"
EVALUATION_RUNTIME_INPUT_PATHS = tuple(PROVENANCE_SOURCE_PATHS)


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
        "scheme": "phase8_source_files_sha256_v2",
        "implementation_base_commit": _git_output("rev-parse", "HEAD"),
        "implementation_sources_sha256": {path: sha256_file(REPO_ROOT / path) for path in PROVENANCE_SOURCE_PATHS},
    }


def _verify_implementation_provenance(provenance: Any) -> None:
    if (
        not isinstance(provenance, dict)
        or provenance.get("scheme") != "phase8_source_files_sha256_v2"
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


def _validate_input_relative_path(value: str) -> tuple[str, ...]:
    path = PurePosixPath(value)
    if (
        not value
        or "\\" in value
        or path.is_absolute()
        or path.as_posix() != value
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise Phase8ProtocolError(f"non-canonical evaluation input path: {value!r}")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise Phase8ProtocolError(f"evaluation input path is not valid UTF-8: {value!r}") from exc
    return path.parts


def _supports_descriptor_relative_access() -> bool:
    return bool(
        os.name == "posix"
        and hasattr(os, "O_NOFOLLOW")
        and hasattr(os, "O_DIRECTORY")
        and os.open in os.supports_dir_fd
        and os.stat in os.supports_dir_fd
        and os.scandir in os.supports_fd
    )


def _input_directory_flags() -> int:
    if not _supports_descriptor_relative_access():
        raise Phase8ProtocolError("evaluation input hashing requires POSIX descriptor-relative no-follow access")
    return os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)


def _open_input_directory(parent_fd: int, name: str, display_path: str) -> int:
    try:
        fd = os.open(name, _input_directory_flags(), dir_fd=parent_fd)
    except OSError as exc:
        raise Phase8ProtocolError(f"evaluation input directory is missing or unsafe: {display_path}") from exc
    if not stat.S_ISDIR(os.fstat(fd).st_mode):
        os.close(fd)
        raise Phase8ProtocolError(f"evaluation input path is not a directory: {display_path}")
    return fd


def _open_input_parent(root_fd: int, parts: tuple[str, ...], display_path: str) -> int:
    current_fd = os.dup(root_fd)
    try:
        for component in parts:
            next_fd = _open_input_directory(current_fd, component, display_path)
            os.close(current_fd)
            current_fd = next_fd
        return current_fd
    except Exception:
        os.close(current_fd)
        raise


def _hash_input_file_at(parent_fd: int, name: str, relative_path: str, expected_stat: os.stat_result) -> str:
    if not stat.S_ISREG(expected_stat.st_mode):
        raise Phase8ProtocolError(f"evaluation input is a symlink or special file: {relative_path}")
    try:
        fd = os.open(
            name,
            os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0),
            dir_fd=parent_fd,
        )
    except OSError as exc:
        raise Phase8ProtocolError(f"cannot safely open evaluation input: {relative_path}") from exc
    try:
        opened_stat = os.fstat(fd)
        if (
            not stat.S_ISREG(opened_stat.st_mode)
            or (opened_stat.st_dev, opened_stat.st_ino) != (expected_stat.st_dev, expected_stat.st_ino)
            or opened_stat.st_size != expected_stat.st_size
            or opened_stat.st_mtime_ns != expected_stat.st_mtime_ns
            or opened_stat.st_ctime_ns != expected_stat.st_ctime_ns
        ):
            raise Phase8ProtocolError(f"evaluation input changed while opening: {relative_path}")
        digest = hashlib.sha256()
        while block := os.read(fd, 1024 * 1024):
            digest.update(block)
        final_stat = os.fstat(fd)
        if (
            (final_stat.st_dev, final_stat.st_ino) != (opened_stat.st_dev, opened_stat.st_ino)
            or final_stat.st_size != opened_stat.st_size
            or final_stat.st_mtime_ns != opened_stat.st_mtime_ns
            or final_stat.st_ctime_ns != opened_stat.st_ctime_ns
        ):
            raise Phase8ProtocolError(f"evaluation input changed while hashing: {relative_path}")
        return digest.hexdigest()
    finally:
        os.close(fd)


def _hash_evaluation_inputs_plain(
    task_ids: list[str],
    *,
    repo_root: Path = REPO_ROOT,
    runtime_paths: tuple[str, ...] = EVALUATION_RUNTIME_INPUT_PATHS,
) -> dict[str, str]:
    root = Path(repo_root).resolve(strict=True)
    hashes: dict[str, str] = {}
    for relative_path in sorted(runtime_paths):
        parts = _validate_input_relative_path(relative_path)
        if not parts:
            raise Phase8ProtocolError(f"runtime input path is empty: {relative_path}")
        path = root.joinpath(*parts)
        if path.is_symlink() or not path.is_file():
            raise Phase8ProtocolError(f"evaluation input is a symlink or not a regular file: {relative_path}")
        hashes[relative_path] = sha256_file(path)
    for task_id in sorted(task_ids):
        task_root = root / "benchmark" / "tasks" / "train" / task_id
        if task_root.is_symlink() or not task_root.is_dir():
            raise Phase8ProtocolError(f"evaluation task input is missing or not a directory: {task_id}")
        for candidate in sorted(task_root.rglob("*")):
            relative_path = candidate.relative_to(root).as_posix()
            if candidate.is_symlink():
                raise Phase8ProtocolError(f"symlinked evaluation task input is forbidden: {relative_path}")
            if candidate.is_dir():
                continue
            if not candidate.is_file():
                raise Phase8ProtocolError(f"special evaluation task input is forbidden: {relative_path}")
            hashes[relative_path] = sha256_file(candidate)
    return dict(sorted(hashes.items()))


def _hash_evaluation_inputs(
    task_ids: list[str],
    *,
    repo_root: Path = REPO_ROOT,
    runtime_paths: tuple[str, ...] = EVALUATION_RUNTIME_INPUT_PATHS,
) -> dict[str, str]:
    if len(task_ids) != len(set(task_ids)):
        raise Phase8ProtocolError("duplicate task IDs in evaluation input fingerprint request")
    for task_id in task_ids:
        if re.fullmatch(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*", task_id) is None:
            raise Phase8ProtocolError(f"invalid task ID in evaluation input fingerprint: {task_id!r}")

    if not _supports_descriptor_relative_access():
        return _hash_evaluation_inputs_plain(task_ids, repo_root=repo_root, runtime_paths=runtime_paths)
    flags = _input_directory_flags()
    root = Path(repo_root).resolve(strict=True)
    try:
        root_fd = os.open(root, flags)
    except OSError as exc:
        raise Phase8ProtocolError(f"evaluation repository root is not a real directory: {root}") from exc

    def signature(info: os.stat_result) -> tuple[int, int, int, int, int, int]:
        return (
            stat.S_IFMT(info.st_mode),
            info.st_dev,
            info.st_ino,
            info.st_size,
            info.st_mtime_ns,
            info.st_ctime_ns,
        )

    def collect_inventory() -> tuple[dict[str, tuple[int, int, int, int, int, int]], dict[str, os.stat_result]]:
        inventory: dict[str, tuple[int, int, int, int, int, int]] = {}
        file_stats: dict[str, os.stat_result] = {}

        def record_entry(relative_path: str, info: os.stat_result) -> None:
            current = signature(info)
            previous = inventory.get(relative_path)
            if previous is not None and previous != current:
                raise Phase8ProtocolError(f"evaluation input path changed while enumerating: {relative_path}")
            inventory[relative_path] = current

        def record_directory(relative_path: str, fd: int) -> None:
            info = os.fstat(fd)
            if not stat.S_ISDIR(info.st_mode):
                raise Phase8ProtocolError(f"evaluation input directory changed type: {relative_path}")
            record_entry(relative_path, info)

        def open_parent(parts: tuple[str, ...], display_path: str) -> int:
            current_fd = os.dup(root_fd)
            prefix: list[str] = []
            try:
                for component in parts:
                    prefix.append(component)
                    next_fd = _open_input_directory(current_fd, component, display_path)
                    os.close(current_fd)
                    current_fd = next_fd
                    record_directory("/".join(prefix), current_fd)
                return current_fd
            except Exception:
                os.close(current_fd)
                raise

        def record_file(parent_fd: int, name: str, relative_path: str) -> None:
            try:
                info = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
            except OSError as exc:
                raise Phase8ProtocolError(f"cannot inspect evaluation input: {relative_path}") from exc
            if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
                raise Phase8ProtocolError(f"evaluation input is a symlink or special file: {relative_path}")
            record_entry(relative_path, info)
            file_stats[relative_path] = info

        def walk_task_tree(directory_fd: int, relative_directory: str) -> None:
            before = os.fstat(directory_fd)
            record_directory(relative_directory, directory_fd)
            try:
                with os.scandir(directory_fd) as entries:
                    names = sorted(entry.name for entry in entries)
            except OSError as exc:
                raise Phase8ProtocolError(f"cannot enumerate evaluation task input: {relative_directory}") from exc
            for name in names:
                relative_path = f"{relative_directory}/{name}"
                try:
                    info = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
                except OSError as exc:
                    raise Phase8ProtocolError(f"cannot inspect evaluation task input: {relative_path}") from exc
                if stat.S_ISLNK(info.st_mode):
                    raise Phase8ProtocolError(f"symlinked evaluation task input is forbidden: {relative_path}")
                if stat.S_ISDIR(info.st_mode):
                    child_fd = _open_input_directory(directory_fd, name, relative_path)
                    try:
                        if signature(os.fstat(child_fd)) != signature(info):
                            raise Phase8ProtocolError(
                                f"evaluation task directory changed while walking: {relative_path}"
                            )
                        walk_task_tree(child_fd, relative_path)
                    finally:
                        os.close(child_fd)
                elif stat.S_ISREG(info.st_mode):
                    record_entry(relative_path, info)
                    file_stats[relative_path] = info
                else:
                    raise Phase8ProtocolError(f"special evaluation task input is forbidden: {relative_path}")
            if signature(os.fstat(directory_fd)) != signature(before):
                raise Phase8ProtocolError(f"evaluation task directory changed while enumerating: {relative_directory}")

        for relative_path in sorted(runtime_paths):
            parts = _validate_input_relative_path(relative_path)
            if not parts:
                raise Phase8ProtocolError(f"runtime input path is empty: {relative_path}")
            parent_fd = open_parent(parts[:-1], relative_path)
            try:
                record_file(parent_fd, parts[-1], relative_path)
            finally:
                os.close(parent_fd)

        for task_id in sorted(task_ids):
            relative_directory = f"benchmark/tasks/train/{task_id}"
            task_fd = open_parent(_validate_input_relative_path(relative_directory), relative_directory)
            try:
                walk_task_tree(task_fd, relative_directory)
            finally:
                os.close(task_fd)
        return inventory, file_stats

    try:
        inventory_before, file_stats = collect_inventory()
        hashes: dict[str, str] = {}
        for relative_path, expected_stat in sorted(file_stats.items()):
            parts = _validate_input_relative_path(relative_path)
            parent_fd = _open_input_parent(root_fd, parts[:-1], relative_path)
            try:
                hashes[relative_path] = _hash_input_file_at(
                    parent_fd,
                    parts[-1],
                    relative_path,
                    expected_stat,
                )
            finally:
                os.close(parent_fd)
        inventory_after, _ = collect_inventory()
        if inventory_before != inventory_after:
            raise Phase8ProtocolError("evaluation input inventory changed while fingerprinting")
        try:
            reopened_root_fd = os.open(root, flags)
        except OSError as exc:
            raise Phase8ProtocolError("evaluation repository root changed while fingerprinting") from exc
        try:
            before_root = os.fstat(root_fd)
            after_root = os.fstat(reopened_root_fd)
            if (before_root.st_dev, before_root.st_ino) != (after_root.st_dev, after_root.st_ino):
                raise Phase8ProtocolError("evaluation repository root changed while fingerprinting")
        finally:
            os.close(reopened_root_fd)
    finally:
        os.close(root_fd)

    return dict(sorted(hashes.items()))


def _evaluation_inputs_record(
    task_ids: list[str],
    *,
    repo_root: Path = REPO_ROOT,
    runtime_paths: tuple[str, ...] = EVALUATION_RUNTIME_INPUT_PATHS,
) -> dict[str, Any]:
    files = _hash_evaluation_inputs(task_ids, repo_root=repo_root, runtime_paths=runtime_paths)
    canonical = json.dumps(
        [{"path": path, "sha256": digest} for path, digest in files.items()],
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode("ascii")
    return {
        "scheme": EVALUATION_INPUT_SCHEME,
        "files_sha256": files,
        "sha256": hashlib.sha256(canonical).hexdigest(),
    }


def _verify_evaluation_inputs(
    record: Any,
    task_ids: list[str],
    *,
    repo_root: Path = REPO_ROOT,
    runtime_paths: tuple[str, ...] = EVALUATION_RUNTIME_INPUT_PATHS,
) -> None:
    if not isinstance(record, dict) or record != _evaluation_inputs_record(
        task_ids,
        repo_root=repo_root,
        runtime_paths=runtime_paths,
    ):
        raise Phase8ProtocolError("Phase 8 evaluation-input fingerprint mismatch")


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
        "created_utc": "2026-12-25T05:00:00Z",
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
        "evaluation_inputs": _evaluation_inputs_record(allowlist),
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
    if (REPO_ROOT / PHASE7_MANIFEST_RELATIVE).is_file():
        expected_task_ids, expected_allowlist_hash = build_train_validation_allowlist(REPO_ROOT)
    else:
        expected_task_ids, expected_allowlist_hash = build_train_validation_allowlist(
            REPO_ROOT, excluded_task_ids=manifest.get("training_tasks_excluded", [])
        )
    if task_ids != expected_task_ids:
        raise Phase8ProtocolError("validation task list differs from the frozen train-only allowlist")
    _verify_evaluation_inputs(manifest.get("evaluation_inputs"), task_ids)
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
    if (REPO_ROOT / PHASE7_MANIFEST_RELATIVE).is_file():
        artifacts = verify_phase7_artifacts(REPO_ROOT)
        if manifest.get("adapter", {}).get("sha256") != artifacts["checkpoint_sha256"]:
            raise Phase8ProtocolError("Phase 8 adapter hash mismatch")
        if manifest.get("phase7_input_manifest", {}).get("sha256") != artifacts["manifest_sha256"]:
            raise Phase8ProtocolError("Phase 7 input manifest hash mismatch")
    base_record = manifest.get("base_model", {})
    base_path = Path(str(base_record.get("local_path", "")))
    if base_path.is_dir() and base_record.get("sha256") != sha256_tree(base_path):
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

    if (REPO_ROOT / PHASE7_MANIFEST_RELATIVE).is_file():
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
