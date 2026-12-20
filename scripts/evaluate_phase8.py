#!/usr/bin/env python
"""Run the frozen, paired Phase 8 train-only 3B base-vs-LoRA evaluation."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import os
import re
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.context_budget import prompt_hash  # noqa: E402
from analysis.phase8_evaluation import (  # noqa: E402
    BASE_MODEL_NAME,
    BASE_MODEL_REVISION,
    CHECKPOINT_RELATIVE,
    PHASE8_CONTEXT_POLICY_RELATIVE,
    PHASE8_CONTEXT_POLICY_VERSION,
    PHASE8_RUN_ID,
    deny_heldout,
    paired_task_analysis,
    sha256_file,
    sha256_tree,
    verify_phase7_artifacts,
)
from analysis.trace import (  # noqa: E402
    SCHEMA_VERSION,
    TraceError,
    secure_append_bytes_beneath,
    secure_atomic_write_bytes_beneath,
    secure_create_directory_beneath,
    secure_read_optional_bytes_beneath,
    secure_read_private_log_immutable,
    secure_write_private_log_immutable,
    validate_row,
)
from scripts.collect_baseline_rollouts import (  # noqa: E402
    BaselineConfig,
    RolloutOutcome,
    run_one_rollout,
)
from scripts.phase8_cpu_preflight import (  # noqa: E402
    CONFIG_PATH,
    MANIFEST_PATH,
    PROVENANCE_SOURCE_PATHS,
    Phase8ProtocolError,
    heldout_seal_ok,
    verify_manifest,
)
from training.vllm_adapter import NativeVLLMAdapter, VLLMAdapterError, verify_local_model_revision  # noqa: E402

log = logging.getLogger("phase8.evaluate")
BASELINE_CONFIG_PATH = REPO_ROOT / "configs" / "eval" / "baseline_phase6.yaml"
VLLM_VERSION = "0.6.1.post2"
RUN_ID = PHASE8_RUN_ID
CHECKPOINT_ID_BASE = f"base_3b@{BASE_MODEL_REVISION}"
CHECKPOINT_ID_LORA = "phase7-one-step-lora"
GPU_AUTHORIZATION_SCHEMA = "phase8_gpu_authorization_v2"
GPU_SMOKE_AUTHORIZATION_PURPOSE = "phase8_v3_gpu_smoke"
GPU_INFERENCE_AUTHORIZATION_PURPOSE = "phase8_v3_inference"
GPU_AUTHORIZATION_PURPOSE = GPU_INFERENCE_AUTHORIZATION_PURPOSE
GPU_AUTHORIZATION_GROUP = "gpuusers"


class Phase8ExecutionError(RuntimeError):
    """The frozen Phase 8 execution plan cannot be completed safely."""


def validate_run_id(run_id: str) -> str:
    if run_id != PHASE8_RUN_ID:
        raise Phase8ExecutionError(f"Phase 8 structured-context evaluation requires fresh run ID {PHASE8_RUN_ID!r}")
    return run_id


def _arg_run_id(value: str) -> str:
    try:
        return validate_run_id(value)
    except Phase8ExecutionError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def output_root_for_run_id(run_id: str) -> Path:
    return REPO_ROOT / "results" / "raw" / validate_run_id(run_id)


def _build_run_identity(
    run_id: str,
    manifest_sha: str,
    evaluation_inputs_sha256: str,
    checkpoint_sha: str,
    provenance: dict[str, Any],
    context_policy_sha256: str,
) -> tuple[dict[str, Any], str]:
    run_id = validate_run_id(run_id)
    source_sha = provenance.get("source_sha256", {}).get("scripts/evaluate_phase8.py")
    if not isinstance(source_sha, str) or re.fullmatch(r"[0-9a-f]{64}", source_sha) is None:
        raise Phase8ExecutionError("evaluator source SHA-256 is missing or malformed")
    identity: dict[str, Any] = {
        "run_id": run_id,
        "evaluator_git_commit": str(provenance.get("git_commit", "")),
        "evaluator_source_sha256": source_sha,
        "validation_manifest_sha256": manifest_sha,
        "evaluation_inputs_sha256": evaluation_inputs_sha256,
        "base_model_revision": BASE_MODEL_REVISION,
        "lora_checkpoint_sha256": checkpoint_sha,
        "authorization_purpose": GPU_INFERENCE_AUTHORIZATION_PURPOSE,
        "gpu_index": 0,
        "context_policy_version": PHASE8_CONTEXT_POLICY_VERSION,
        "context_policy_sha256": context_policy_sha256,
    }
    if (
        re.fullmatch(r"[0-9a-f]{40}", identity["evaluator_git_commit"]) is None
        or re.fullmatch(r"[0-9a-f]{64}", manifest_sha) is None
        or re.fullmatch(r"[0-9a-f]{64}", evaluation_inputs_sha256) is None
        or re.fullmatch(r"[0-9a-f]{64}", checkpoint_sha) is None
        or re.fullmatch(r"[0-9a-f]{64}", context_policy_sha256) is None
    ):
        raise Phase8ExecutionError("run identity contains malformed Git or artifact hashes")
    canonical = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return identity, hashlib.sha256(canonical).hexdigest()


class Phase8NativeVLLMAdapter(NativeVLLMAdapter):
    """Native vLLM client whose generation call is explicitly inference-only."""

    def __init__(self, *args: Any, torch_module: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._torch = torch_module

    def create_chat_completion(self, **kwargs: Any) -> Any:
        with self._torch.inference_mode():
            return super().create_chat_completion(**kwargs)


def _git_status_clean() -> None:
    result = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        raise Phase8ExecutionError(f"git status failed: {result.stderr.strip()}")
    if result.stdout.strip():
        raise Phase8ExecutionError("working tree is not clean; commit/freeze evaluator and protocol first")


def _execution_provenance() -> dict[str, Any]:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        raise Phase8ExecutionError(f"cannot identify evaluator Git commit: {result.stderr.strip()}")
    return {
        "git_commit": result.stdout.strip(),
        "source_sha256": {path: sha256_file(REPO_ROOT / path) for path in PROVENANCE_SOURCE_PATHS},
    }


def _read_user_issued_authorization(path: Path) -> dict[str, Any]:
    """Read an explicit authorization artifact for the current gpuusers user.

    Root ownership is not a project requirement. The institutional trust
    boundary is the managed Unix account and its membership in ``gpuusers``.
    Descriptor-relative, no-follow reads still protect the artifact from path
    traversal, symlink substitution, hard-link replacement, and mid-read
    mutation.
    """
    path = Path(path)
    if not path.is_absolute() or ".." in path.parts or path == Path("/"):
        raise Phase8ExecutionError("GPU authorization must be an absolute path without traversal")
    try:
        path.relative_to(REPO_ROOT)
    except ValueError:
        pass
    else:
        raise Phase8ExecutionError("GPU authorization must be stored outside the evaluation repository")
    if os.name != "posix" or not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_DIRECTORY"):
        raise Phase8ExecutionError("GPU authorization requires POSIX no-follow filesystem access")
    if not hasattr(os, "geteuid"):
        raise Phase8ExecutionError("GPU authorization requires a POSIX user identity")
    euid = os.geteuid()
    try:
        import grp

        group = grp.getgrnam(GPU_AUTHORIZATION_GROUP)
    except (ImportError, KeyError) as exc:
        raise Phase8ExecutionError(
            f"required GPU authorization group is unavailable: {GPU_AUTHORIZATION_GROUP}"
        ) from exc
    if group.gr_gid not in set(os.getgroups()) | {os.getgid()}:
        raise Phase8ExecutionError(f"current user is not a member of {GPU_AUTHORIZATION_GROUP}")

    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    current_fd = os.open("/", flags)
    file_fd: int | None = None
    try:
        root_info = os.fstat(current_fd)
        if not stat.S_ISDIR(root_info.st_mode):
            raise Phase8ExecutionError("GPU authorization filesystem root is not a directory")
        for component in path.parts[1:-1]:
            next_fd = os.open(component, flags, dir_fd=current_fd)
            os.close(current_fd)
            current_fd = next_fd
            info = os.fstat(current_fd)
            mode = stat.S_IMODE(info.st_mode)
            safe_sticky_system_dir = info.st_uid == 0 and bool(info.st_mode & stat.S_ISVTX)
            if (
                not stat.S_ISDIR(info.st_mode)
                or info.st_uid not in {0, euid}
                or (mode & 0o022 and not safe_sticky_system_dir)
            ):
                raise Phase8ExecutionError(
                    "GPU authorization parent directories must be root-owned or user-owned and non-writable"
                )

        file_fd = os.open(
            path.parts[-1],
            os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0),
            dir_fd=current_fd,
        )
        info = os.fstat(file_fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != euid
            or info.st_nlink != 1
            or stat.S_IMODE(info.st_mode) & 0o222
            or stat.S_IMODE(info.st_mode) & 0o077
            or not stat.S_IMODE(info.st_mode) & 0o400
        ):
            raise Phase8ExecutionError("GPU authorization must be a user-owned 0400 regular file")
        chunks = []
        size = 0
        while block := os.read(file_fd, 16_384):
            size += len(block)
            if size > 65_536:
                raise Phase8ExecutionError("GPU authorization file exceeds the 64 KiB limit")
            chunks.append(block)
        final_info = os.fstat(file_fd)
        entry = os.stat(path.parts[-1], dir_fd=current_fd, follow_symlinks=False)
        if (
            (final_info.st_dev, final_info.st_ino) != (info.st_dev, info.st_ino)
            or final_info.st_size != info.st_size
            or final_info.st_mtime_ns != info.st_mtime_ns
            or final_info.st_ctime_ns != info.st_ctime_ns
            or not stat.S_ISREG(entry.st_mode)
            or (entry.st_dev, entry.st_ino) != (info.st_dev, info.st_ino)
        ):
            raise Phase8ExecutionError("GPU authorization changed while being read")
        try:
            record = json.loads(b"".join(chunks).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise Phase8ExecutionError("GPU authorization is not valid UTF-8 JSON") from exc
        if not isinstance(record, dict):
            raise Phase8ExecutionError("GPU authorization must be a JSON object")
        if record.get("authorized_uid") != euid or record.get("authorized_group") != GPU_AUTHORIZATION_GROUP:
            raise Phase8ExecutionError("GPU authorization is not bound to the current gpuusers user")
        return record
    except OSError as exc:
        raise Phase8ExecutionError(f"cannot safely read external user GPU authorization: {path}") from exc
    finally:
        if file_fd is not None:
            os.close(file_fd)
        os.close(current_fd)


def _validate_gpu_authorization_record(
    record: Any,
    *,
    evaluation_commit: str,
    evaluator_source_sha256: str,
    run_id: str,
    manifest_sha256: str,
    evaluation_inputs_sha256: str,
    base_model_revision: str,
    adapter_checkpoint_sha256: str,
    required_purpose: str,
) -> None:
    if required_purpose not in {
        GPU_SMOKE_AUTHORIZATION_PURPOSE,
        GPU_INFERENCE_AUTHORIZATION_PURPOSE,
    }:
        raise Phase8ExecutionError("GPU authorization requested for an unsupported purpose")
    required = {
        "schema": GPU_AUTHORIZATION_SCHEMA,
        "approved": True,
        "evaluation_commit": evaluation_commit,
        "evaluator_source_sha256": evaluator_source_sha256,
        "run_id": run_id,
        "validation_manifest_sha256": manifest_sha256,
        "evaluation_inputs_sha256": evaluation_inputs_sha256,
        "base_model_revision": base_model_revision,
        "adapter_checkpoint_sha256": adapter_checkpoint_sha256,
        "gpu_index": 0,
        "purpose": required_purpose,
        "authorization_mode": "non_root_user",
        "authorized_uid": None,
        "authorized_group": GPU_AUTHORIZATION_GROUP,
    }
    if not isinstance(record, dict) or set(record) != {*required, "operator_approval"}:
        raise Phase8ExecutionError("GPU authorization fields are missing, extra, or malformed")
    if type(record.get("approved")) is not bool or record["approved"] is not True:
        raise Phase8ExecutionError("GPU authorization does not contain explicit operator approval")
    if type(record.get("gpu_index")) is not int or record["gpu_index"] != 0:
        raise Phase8ExecutionError("GPU authorization is not bound to GPU index 0")
    if record.get("authorization_mode") != "non_root_user":
        raise Phase8ExecutionError("GPU authorization is not a non-root user authorization")
    if type(record.get("authorized_uid")) is not int or record["authorized_uid"] < 0:
        raise Phase8ExecutionError("GPU authorization has an invalid authorized user identity")
    if hasattr(os, "geteuid") and record["authorized_uid"] != os.geteuid():
        raise Phase8ExecutionError("GPU authorization is bound to a different user")
    if record.get("authorized_group") != GPU_AUTHORIZATION_GROUP:
        raise Phase8ExecutionError("GPU authorization group does not match the managed GPU group")
    operator_approval = record.get("operator_approval")
    if not isinstance(operator_approval, str) or not operator_approval.strip():
        raise Phase8ExecutionError("GPU authorization lacks an explicit operator approval record")
    for field, expected in required.items():
        if field == "authorized_uid":
            continue
        if record.get(field) != expected:
            raise Phase8ExecutionError(f"GPU authorization {field} does not match this evaluation")


def _authorize_gpu0_inference(
    authorization_file: Path | None,
    manifest: dict[str, Any],
    *,
    required_purpose: str = GPU_INFERENCE_AUTHORIZATION_PURPOSE,
) -> None:
    if authorization_file is None:
        raise Phase8ExecutionError(
            "GPU execution requires an externally issued authorization file; the purpose-specific CLI flag is not approval"
        )
    try:
        verify_manifest(manifest)
    except Phase8ProtocolError as exc:
        raise Phase8ExecutionError(f"cannot authorize an invalid validation manifest: {exc}") from exc
    _git_status_clean()
    disk_manifest_bytes = secure_read_optional_bytes_beneath(MANIFEST_PATH, root=REPO_ROOT)
    if disk_manifest_bytes is None:
        raise Phase8ExecutionError("validation manifest is missing from the evaluation checkout")
    try:
        disk_manifest = json.loads(disk_manifest_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise Phase8ExecutionError("validation manifest is not valid UTF-8 JSON") from exc
    if disk_manifest != manifest:
        raise Phase8ExecutionError("supplied manifest differs from the frozen validation manifest")
    evaluation_inputs = manifest.get("evaluation_inputs")
    evaluation_inputs_sha256 = evaluation_inputs.get("sha256") if isinstance(evaluation_inputs, dict) else None
    if not isinstance(evaluation_inputs_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", evaluation_inputs_sha256) is None:
        raise Phase8ExecutionError("validation manifest evaluation-input digest is malformed")
    provenance = _execution_provenance()
    source_sha = provenance.get("source_sha256", {}).get("scripts/evaluate_phase8.py")
    if not isinstance(source_sha, str) or re.fullmatch(r"[0-9a-f]{64}", source_sha) is None:
        raise Phase8ExecutionError("evaluator source SHA-256 is missing or malformed")
    run_id = manifest.get("run_id")
    try:
        run_id = validate_run_id(run_id)
    except Phase8ExecutionError as exc:
        raise Phase8ExecutionError("authorization manifest has an unsupported run ID") from exc
    adapter = manifest.get("adapter")
    checkpoint_sha = adapter.get("sha256") if isinstance(adapter, dict) else None
    base_model = manifest.get("base_model")
    model_revision = base_model.get("revision") if isinstance(base_model, dict) else None
    if not isinstance(checkpoint_sha, str) or re.fullmatch(r"[0-9a-f]{64}", checkpoint_sha) is None:
        raise Phase8ExecutionError("validation manifest adapter checkpoint SHA-256 is malformed")
    if not isinstance(model_revision, str) or not model_revision:
        raise Phase8ExecutionError("validation manifest model revision is malformed")
    _validate_gpu_authorization_record(
        _read_user_issued_authorization(Path(authorization_file)),
        evaluation_commit=provenance["git_commit"],
        evaluator_source_sha256=source_sha,
        run_id=run_id,
        manifest_sha256=hashlib.sha256(disk_manifest_bytes).hexdigest(),
        evaluation_inputs_sha256=evaluation_inputs_sha256,
        base_model_revision=model_revision,
        adapter_checkpoint_sha256=checkpoint_sha,
        required_purpose=required_purpose,
    )


def _install_heldout_path_denial() -> None:
    """Deny runtime filesystem operations naming the sealed held-out task tree."""
    audit_state = threading.local()

    def guard(event: str, args: tuple[Any, ...]) -> None:
        if (
            getattr(audit_state, "checking_path", False)
            or event not in {"open", "os.listdir", "os.scandir", "os.stat", "os.chdir"}
            or not args
        ):
            return
        path_arg = args[0]
        if not isinstance(path_arg, (str, bytes, os.PathLike)):
            return
        audit_state.checking_path = True
        try:
            denied = _is_denied_heldout_path(path_arg)
        finally:
            audit_state.checking_path = False
        if denied:
            raise PermissionError("Phase 8 evaluator denies access to benchmark/tasks/heldout")

    sys.addaudithook(guard)


def _is_denied_heldout_path(path_value: str | bytes | os.PathLike[str]) -> bool:
    heldout = REPO_ROOT / "benchmark" / "tasks" / "heldout"
    value = os.fsdecode(os.fspath(path_value))
    path = Path(value)
    if not path.is_absolute():
        path = REPO_ROOT / path
    try:
        resolved_heldout = heldout.resolve(strict=False)
        resolved_path = path.resolve(strict=False)
    except (OSError, RuntimeError):
        return True
    return resolved_path == resolved_heldout or resolved_heldout in resolved_path.parents


def _check_host_preconditions(
    *,
    authorization_file: Path | None = None,
    required_purpose: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if required_purpose is not None:
        if authorization_file is None:
            raise Phase8ExecutionError("GPU host checks require purpose-specific external authorization")
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        _authorize_gpu0_inference(
            authorization_file,
            manifest,
            required_purpose=required_purpose,
        )
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
            raise Phase8ExecutionError("authorized execution requires CUDA_VISIBLE_DEVICES=0 exactly")
        if not torch_available():
            raise Phase8ExecutionError("PyTorch is required at the authorized GPU execution boundary")
        import torch

        if torch.cuda.device_count() != 1:
            raise Phase8ExecutionError(
                f"expected exactly one visible CUDA device (physical GPU 0), found {torch.cuda.device_count()}"
            )
        if not torch.cuda.is_available():
            raise Phase8ExecutionError("CUDA is unavailable; refusing model initialization")
        if torch.cuda.current_device() != 0:
            raise Phase8ExecutionError("visible CUDA device index is not 0")
        if hasattr(torch.cuda, "mem_get_info"):
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            if free_bytes < 20 * 1024**3:
                raise Phase8ExecutionError(
                    f"GPU 0 has less than 20 GiB free ({free_bytes // (1024**3)} GiB free of {total_bytes // (1024**3)} GiB)"
                )
    else:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    from importlib.metadata import PackageNotFoundError, version

    try:
        installed_vllm = version("vllm")
    except PackageNotFoundError as exc:
        raise Phase8ExecutionError("vLLM is not installed in the serving environment") from exc
    if installed_vllm != VLLM_VERSION:
        raise Phase8ExecutionError(f"Phase 8 requires vLLM {VLLM_VERSION}, found {installed_vllm}")

    verify_manifest(manifest)
    heldout_seal_ok()
    _git_status_clean()
    if sha256_file(CONFIG_PATH) != manifest["config"]["sha256"]:
        raise Phase8ExecutionError("Phase 8 config changed after manifest freeze")
    if manifest["task_split"] != "train" or manifest["heldout_enabled"] is not False:
        raise Phase8ExecutionError("held-out evaluation is not permitted")
    deny_heldout(manifest["task_ids"], REPO_ROOT)

    model_path = Path(manifest["base_model"]["local_path"])
    if not model_path.is_dir():
        raise Phase8ExecutionError(f"pinned base model snapshot missing: {model_path}")
    try:
        verify_local_model_revision(model_path, BASE_MODEL_REVISION)
    except VLLMAdapterError as exc:
        raise Phase8ExecutionError(f"pinned base model revision verification failed: {exc}") from exc

    checkpoint_path = REPO_ROOT / CHECKPOINT_RELATIVE
    checkpoint_sha = sha256_tree(checkpoint_path)
    if checkpoint_sha != manifest["adapter"]["sha256"]:
        raise Phase8ExecutionError("Phase 7 LoRA checkpoint hash mismatch before model loading")
    return manifest, {"base": model_path, "adapter": checkpoint_path}


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def _load_tokenizer_and_config(manifest: dict[str, Any], run_id: str) -> tuple[Any, BaselineConfig]:
    from analysis.context_budget import TokenizerUnavailableError, load_tokenizer

    policy_record = manifest.get("context_policy")
    if (
        not isinstance(policy_record, dict)
        or policy_record.get("version") != PHASE8_CONTEXT_POLICY_VERSION
        or policy_record.get("path") != PHASE8_CONTEXT_POLICY_RELATIVE
        or policy_record.get("sha256") != sha256_file(REPO_ROOT / PHASE8_CONTEXT_POLICY_RELATIVE)
    ):
        raise Phase8ExecutionError("Phase 8 v3 structured context-policy identity/hash mismatch")
    policy = policy_record.get("settings")
    if not isinstance(policy, dict):
        raise Phase8ExecutionError("Phase 8 v3 context-policy settings are missing")
    raw = yaml.safe_load(BASELINE_CONFIG_PATH.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise Phase8ExecutionError("baseline prompt config is not a mapping")
    raw = copy.deepcopy(raw)
    raw["model"].update(
        {
            "name": BASE_MODEL_NAME,
            "revision": BASE_MODEL_REVISION,
            "local_path": manifest["base_model"]["local_path"],
            "adapter": None,
            "dtype": "bfloat16",
            "load_in_4bit": False,
        }
    )
    raw["sampling"].update(
        {
            "temperature": manifest["sampling"]["temperature"],
            "top_p": manifest["sampling"]["top_p"],
            "seed": manifest["sampling"]["base_seed"],
            "seed_policy": manifest["sampling"]["seed_policy"],
            "seed_derivation": manifest["sampling"]["seed_derivation"],
            "rollouts_per_task": 8,
        }
    )
    raw["context"]["tokenizer_path"] = manifest["base_model"]["local_path"]
    raw["context"]["max_model_len"] = 8192
    raw["context"]["reserved_completion_tokens"] = raw["sampling"]["max_tokens_per_turn"]
    raw["context"].update(
        {
            "safety_margin_tokens": policy["safety_margin_tokens"],
            "observation_char_cap": policy["observation_char_cap"],
            "min_char_cap": policy["minimum_char_cap"],
            "keep_recent_tool_pairs": policy["recent_complete_tool_call_reply_pairs"],
            "policy_version": policy_record["version"],
            "policy_sha256": policy_record["sha256"],
        }
    )
    raw["episode"]["transport"] = "direct"
    raw["episode"]["timeout_s_per_rollout"] = 900
    raw["tasks"]["split"] = "train"
    raw["tasks"]["heldout_enabled"] = False
    raw["run"]["task_subset"] = list(manifest["task_ids"])
    raw["run"]["rollouts_per_task"] = 8
    raw["run"]["require_reward_variance"] = False
    raw["run"]["min_distinct_rewards"] = 1
    raw["run"]["min_valid_rollouts"] = 200
    raw["output"]["run_id"] = validate_run_id(run_id)
    raw["training"]["capture_token_level"] = False
    raw["server"].update(
        {
            "backend": "native_vllm",
            "vllm_version": VLLM_VERSION,
            "served_model_name": BASE_MODEL_NAME,
            "cuda_visible_devices": "0",
        }
    )
    cfg = BaselineConfig(raw)
    if cfg.model_name != BASE_MODEL_NAME or cfg.model_revision != BASE_MODEL_REVISION:
        raise Phase8ExecutionError("runtime config model identity/revision mismatch")
    if (
        cfg.model_dtype != "bfloat16"
        or cfg.capture_training_trace
        or cfg.max_tokens_per_turn != 1024
        or cfg.max_model_len != 8192
        or cfg.temperature != 1.0
        or cfg.top_p != 1.0
        or cfg.transport != "direct"
        or cfg.prompt_version != "baseline_phase6_v1"
        or cfg.tools_version != "coding_env_tools_v3"
        or cfg.safety_margin_tokens != 64
        or cfg.observation_char_cap != 2000
        or cfg.min_char_cap != 200
        or cfg.keep_recent_tool_pairs != 4
        or cfg.context_policy_version != PHASE8_CONTEXT_POLICY_VERSION
        or cfg.context_policy_sha256 != policy_record["sha256"]
    ):
        raise Phase8ExecutionError("runtime config is not frozen BF16 inference-only")
    try:
        tokenizer = load_tokenizer(cfg.tokenizer_path, revision=cfg.model_revision)
    except TokenizerUnavailableError as exc:
        raise Phase8ExecutionError(f"pinned tokenizer unavailable: {exc}") from exc
    return tokenizer, cfg


def _locate_vllm_model(engine: Any) -> Any:
    executor = getattr(getattr(engine, "llm_engine", None), "model_executor", None)
    candidates = [
        getattr(executor, "driver_worker", None),
        getattr(getattr(executor, "driver_worker", None), "worker", None),
    ]
    for candidate in candidates:
        runner = getattr(candidate, "model_runner", None)
        model = getattr(runner, "model", None)
        if model is not None:
            return model
    raise Phase8ExecutionError("cannot inspect vLLM model runner; refusing unverified inference-only state")


def _freeze_engine_model(engine: Any) -> None:
    model = _locate_vllm_model(engine)
    if not callable(getattr(model, "eval", None)) or not callable(getattr(model, "parameters", None)):
        raise Phase8ExecutionError("vLLM model does not expose standard eval/parameter controls")
    model.eval()
    if getattr(model, "training", None) is not False:
        raise Phase8ExecutionError("vLLM model did not enter eval mode")
    for parameter in model.parameters():
        if getattr(parameter, "requires_grad", None) is not False:
            parameter.requires_grad_(False)
        if parameter.requires_grad:
            raise Phase8ExecutionError("vLLM model has a trainable parameter")


def _load_engine(
    manifest: dict[str, Any],
    paths: dict[str, Path],
    *,
    authorization_file: Path | None,
    required_purpose: str = GPU_INFERENCE_AUTHORIZATION_PURPOSE,
) -> tuple[Any, Any, Any]:
    _authorize_gpu0_inference(
        authorization_file,
        manifest,
        required_purpose=required_purpose,
    )
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise Phase8ExecutionError("authorized inference still requires CUDA_VISIBLE_DEVICES=0 exactly")
    if not torch_available():
        raise Phase8ExecutionError("PyTorch is required at the authorized inference boundary")
    import torch

    if torch.cuda.device_count() != 1 or not torch.cuda.is_available() or torch.cuda.current_device() != 0:
        raise Phase8ExecutionError("authorized inference must expose exactly physical GPU 0")
    if "base" not in paths or "adapter" not in paths:
        raise Phase8ExecutionError("authorized inference paths are incomplete")
    expected_base = Path(manifest["base_model"]["local_path"])
    expected_adapter = REPO_ROOT / CHECKPOINT_RELATIVE
    if Path(os.path.abspath(paths["base"])) != Path(os.path.abspath(expected_base)) or Path(
        os.path.abspath(paths["adapter"])
    ) != Path(os.path.abspath(expected_adapter)):
        raise Phase8ExecutionError("authorized inference paths differ from the frozen model/checkpoint")
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    checkpoint_sha_before = sha256_tree(paths["adapter"])
    if checkpoint_sha_before != manifest["adapter"]["sha256"]:
        raise Phase8ExecutionError("Phase 7 checkpoint changed immediately before model loading")
    engine = LLM(
        model=str(paths["base"]),
        tokenizer=str(paths["base"]),
        revision=BASE_MODEL_REVISION,
        tokenizer_revision=BASE_MODEL_REVISION,
        dtype="bfloat16",
        max_model_len=8192,
        gpu_memory_utilization=0.4,
        tensor_parallel_size=1,
        enable_lora=True,
        max_loras=1,
        max_lora_rank=32,
    )
    _freeze_engine_model(engine)
    adapter_request = LoRARequest(CHECKPOINT_ID_LORA, 1, str(paths["adapter"]))
    return engine, SamplingParams, adapter_request


def _make_adapter(engine: Any, sampling_params: Any, arm: str, adapter_request: Any, torch: Any) -> NativeVLLMAdapter:
    if arm not in {"base_3b", "phase7_lora_3b"}:
        raise Phase8ExecutionError(f"unknown arm: {arm}")
    lora_request = adapter_request if arm == "phase7_lora_3b" else None
    return Phase8NativeVLLMAdapter(
        engine,
        sampling_params,
        model_name=BASE_MODEL_NAME,
        lora_request=lora_request,
        torch_module=torch,
    )


def _pair_key(task_id: str, rollout_index: int) -> str:
    if re.fullmatch(r"[a-z][a-z0-9]*(?:[-_][a-z0-9]+)*", task_id) is None or rollout_index < 0:
        raise Phase8ExecutionError("invalid task/rollout identity for Phase 8 artifact path")
    return f"{task_id}__r{rollout_index:02d}"


def _attempt_id(run_id: str, task_id: str, index: int) -> str:
    return f"{run_id}__{task_id}__r{index:02d}"


def _parse_jsonl_bytes(payload: bytes, path: Path) -> list[dict[str, Any]]:
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise TraceError(f"{path}: public trace is not UTF-8") from exc
    rows = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise TraceError(f"{path}:{number}: not valid JSON - {exc}") from exc
        if not isinstance(row, dict):
            raise TraceError(f"{path}:{number}: public trace rows must be JSON objects")
        rows.append(row)
    return rows


def _public_trace_row_count(run_dir: Path, arm: str) -> int:
    path = run_dir / arm / "rollouts.jsonl"
    try:
        content = secure_read_optional_bytes_beneath(path, root=run_dir)
    except TraceError as exc:
        raise Phase8ExecutionError(f"public trace path is unsafe: {path}") from exc
    return 0 if content is None else len(_parse_jsonl_bytes(content, path))


def _read_run_json(path: Path, run_dir: Path) -> dict[str, Any]:
    try:
        content = secure_read_optional_bytes_beneath(path, root=run_dir)
    except TraceError as exc:
        raise Phase8ExecutionError(f"run artifact path is unsafe: {path}") from exc
    if content is None:
        raise Phase8ExecutionError(f"run artifact is missing: {path}")
    try:
        value = json.loads(content.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise Phase8ExecutionError(f"run artifact is invalid JSON: {path}") from exc
    if not isinstance(value, dict):
        raise Phase8ExecutionError(f"run artifact must be a JSON object: {path}")
    return value


def _write_run_json_atomic(
    run_dir: Path,
    path: Path,
    payload: dict[str, Any],
    *,
    replace: bool = False,
) -> Path:
    content = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    return secure_atomic_write_bytes_beneath(path, content, root=run_dir, mode=0o644, replace=replace)


def _public_prompt_observations(evidence: Any) -> list[dict[str, Any]]:
    observations = evidence.get("prompt_observations") if isinstance(evidence, dict) else None
    if not isinstance(observations, list):
        raise Phase8ExecutionError("private context evidence is missing prompt observations")
    public_fields = {
        "turn_index",
        "phase",
        "prompt_sha256",
        "runtime_rendered_prompt_sha256",
        "prompt_tokens",
        "prompt_token_ids_sha256",
        "returned_prompt_token_ids_sha256",
        "original_prompt_sha256",
        "compacted_prompt_sha256",
        "runtime_original_rendered_prompt_sha256",
        "runtime_compacted_rendered_prompt_sha256",
        "within_budget",
    }
    return [{key: value for key, value in item.items() if key in public_fields} for item in observations]


def _validate_private_prompt_observations(evidence: dict[str, Any]) -> list[dict[str, Any]]:
    observations = evidence.get("prompt_observations")
    if not isinstance(observations, list):
        raise Phase8ExecutionError("private context evidence is missing prompt observations")
    generation_count = 0
    for observation in observations:
        if not isinstance(observation, dict):
            raise Phase8ExecutionError("private prompt observation is malformed")
        if observation.get("phase") != "generation_input":
            continue
        generation_count += 1
        token_ids = observation.get("canonical_prompt_token_ids")
        if (
            not isinstance(token_ids, list)
            or not token_ids
            or any(isinstance(token_id, bool) or not isinstance(token_id, int) for token_id in token_ids)
        ):
            raise Phase8ExecutionError("private prompt evidence lacks canonical token IDs")
        token_sha = prompt_hash(token_ids)
        if (
            observation.get("prompt_tokens") != len(token_ids)
            or observation.get("prompt_token_ids_sha256") != token_sha
            or observation.get("returned_prompt_token_ids_sha256") != token_sha
            or observation.get("prompt_sha256") != token_sha
            or not isinstance(observation.get("runtime_rendered_prompt_sha256"), str)
            or re.fullmatch(r"[0-9a-f]{64}", observation["runtime_rendered_prompt_sha256"]) is None
        ):
            raise Phase8ExecutionError("private prompt ID/runtime telemetry evidence is inconsistent")
    if not generation_count:
        raise Phase8ExecutionError("completed attempt has no exact generation prompt evidence")
    return _public_prompt_observations(evidence)


def _write_private_context_evidence(
    run_dir: Path,
    run_id: str,
    manifest_sha: str,
    context_policy_sha256: str,
    arm: str,
    task_id: str,
    index: int,
    seed: int,
    outcome: RolloutOutcome,
) -> tuple[str, str]:
    relative = Path("private_context") / _pair_key(task_id, index) / f"{arm}.json"
    path = run_dir / relative
    record = {
        "run_id": run_id,
        "attempt_id": _attempt_id(run_id, task_id, index),
        "validation_manifest_sha256": manifest_sha,
        "context_policy_version": PHASE8_CONTEXT_POLICY_VERSION,
        "context_policy_sha256": context_policy_sha256,
        "task_id": task_id,
        "rollout_index": index,
        "sampling_seed": seed,
        "arm": arm,
        "evidence": outcome.private_context_evidence,
    }
    secure_write_private_log_immutable(path, record, root=run_dir)
    private_bytes = secure_read_private_log_immutable(path, root=run_dir)
    return relative.as_posix(), hashlib.sha256(private_bytes).hexdigest()


def _load_complete_pairs(
    run_dir: Path,
    run_id: str,
    manifest_sha: str,
    context_policy_sha256: str | None = None,
    evaluation_inputs_sha256: str | None = None,
    *,
    resume: bool,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, dict[str, Any]]]]:
    run_id = validate_run_id(run_id)
    if run_dir != output_root_for_run_id(run_id):
        raise Phase8ExecutionError("run directory does not match the selected run ID")
    if run_dir.is_symlink():
        raise Phase8ExecutionError(f"refusing a symlinked run directory: {run_dir}")
    if resume and not run_dir.is_dir():
        raise Phase8ExecutionError(f"cannot resume a run without its existing output directory: {run_dir}")
    if not resume and run_dir.exists():
        raise Phase8ExecutionError(f"new run requires a fresh output directory: {run_dir}")
    pairs_dir = run_dir / "pairs"
    if resume and (not pairs_dir.is_dir() or pairs_dir.is_symlink()):
        raise Phase8ExecutionError(f"resume pair directory is missing or unsafe: {pairs_dir}")

    provenance = _execution_provenance()
    checkpoint_sha = verify_phase7_artifacts(REPO_ROOT)["checkpoint_sha256"]
    if context_policy_sha256 is None:
        context_policy_sha256 = sha256_file(REPO_ROOT / PHASE8_CONTEXT_POLICY_RELATIVE)
    if sha256_file(REPO_ROOT / PHASE8_CONTEXT_POLICY_RELATIVE) != context_policy_sha256:
        raise Phase8ExecutionError("active Phase 8 context policy changed after manifest freeze")
    if not isinstance(evaluation_inputs_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", evaluation_inputs_sha256) is None:
        raise Phase8ExecutionError("evaluation-input fingerprint is missing or malformed")
    identity, identity_sha = _build_run_identity(
        run_id,
        manifest_sha,
        evaluation_inputs_sha256,
        checkpoint_sha,
        provenance,
        context_policy_sha256,
    )
    meta_path = run_dir / "run_manifest.json"
    if resume:
        try:
            metadata_bytes = secure_read_optional_bytes_beneath(meta_path, root=run_dir)
        except TraceError as exc:
            raise Phase8ExecutionError(f"run manifest path is unsafe: {meta_path}") from exc
        if metadata_bytes is None:
            raise Phase8ExecutionError("--resume requested but no Phase 8 run manifest exists")
        try:
            saved = json.loads(metadata_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise Phase8ExecutionError(f"run manifest is invalid JSON: {meta_path}") from exc
        if not isinstance(saved, dict):
            raise Phase8ExecutionError("saved run manifest must be a JSON object")
        saved_identity = saved.get("run_identity")
        if (
            saved.get("run_id") != run_id
            or not isinstance(saved_identity, dict)
            or saved_identity.get("run_id") != run_id
        ):
            raise Phase8ExecutionError("saved artifacts lack or belong to a different run identity")
        if saved.get("validation_manifest_sha256") != manifest_sha:
            raise Phase8ExecutionError("existing run artifacts use a different validation manifest")
        if saved.get("evaluation_inputs_sha256") != evaluation_inputs_sha256:
            raise Phase8ExecutionError("existing run artifacts use different evaluation inputs")
        if (
            saved.get("evaluator_git_commit") != provenance["git_commit"]
            or saved.get("execution_source_sha256") != provenance["source_sha256"]
        ):
            raise Phase8ExecutionError("existing run artifacts use different evaluator code provenance")
        if (
            saved.get("base_model") != BASE_MODEL_NAME
            or saved.get("base_revision") != BASE_MODEL_REVISION
            or saved.get("adapter_checkpoint_id") != CHECKPOINT_ID_LORA
            or saved.get("adapter_sha256") != checkpoint_sha
            or saved.get("arms") != ["base_3b", "phase7_lora_3b"]
            or saved.get("inference_only") is not True
            or saved.get("context_policy_version") != PHASE8_CONTEXT_POLICY_VERSION
            or saved.get("context_policy_sha256") != context_policy_sha256
        ):
            raise Phase8ExecutionError("existing run metadata does not match the frozen arm/checkpoint identity")
        if saved.get("run_identity") != identity or saved.get("run_identity_sha256") != identity_sha:
            raise Phase8ExecutionError("saved run identity digest or bound provenance does not match")
    else:
        try:
            secure_create_directory_beneath(run_dir, root=REPO_ROOT)
        except FileExistsError as exc:
            raise Phase8ExecutionError(f"new run output appeared concurrently: {run_dir}") from exc
        except TraceError as exc:
            raise Phase8ExecutionError(f"cannot safely create run output directory: {run_dir}") from exc
        _write_run_json_atomic(
            run_dir,
            meta_path,
            {
                "run_id": run_id,
                "run_identity": identity,
                "run_identity_sha256": identity_sha,
                "validation_manifest_sha256": manifest_sha,
                "evaluation_inputs_sha256": evaluation_inputs_sha256,
                "base_model": BASE_MODEL_NAME,
                "base_revision": BASE_MODEL_REVISION,
                "adapter_checkpoint_id": CHECKPOINT_ID_LORA,
                "adapter_sha256": checkpoint_sha,
                "context_policy_version": PHASE8_CONTEXT_POLICY_VERSION,
                "context_policy_sha256": context_policy_sha256,
                "arms": ["base_3b", "phase7_lora_3b"],
                "inference_only": True,
                "evaluator_git_commit": provenance["git_commit"],
                "execution_source_sha256": provenance["source_sha256"],
            },
        )
    if not resume:
        try:
            secure_create_directory_beneath(pairs_dir, root=run_dir)
        except FileExistsError as exc:
            raise Phase8ExecutionError(f"new run pair directory appeared concurrently: {pairs_dir}") from exc
        except TraceError as exc:
            raise Phase8ExecutionError(f"cannot safely create pair directory: {pairs_dir}") from exc

    failures_path = run_dir / "infrastructure_failures.jsonl"
    try:
        failure_bytes = secure_read_optional_bytes_beneath(failures_path, root=run_dir)
    except TraceError as exc:
        raise Phase8ExecutionError(f"infrastructure failure log path is unsafe: {failures_path}") from exc
    if failure_bytes:
        raise Phase8ExecutionError("run already has infrastructure-invalid rows; do not retry or analyse")
    existing: dict[str, dict[str, Any]] = {}
    for path in sorted(pairs_dir.glob("*.json")):
        payload = _read_run_json(path, run_dir)
        key = _pair_key(str(payload.get("task_id", "")), int(payload.get("rollout_index", -1)))
        if (
            path.name != f"{key}.json"
            or key in existing
            or payload.get("run_id") != run_id
            or payload.get("validation_manifest_sha256") != manifest_sha
            or payload.get("context_policy_version") != PHASE8_CONTEXT_POLICY_VERSION
            or payload.get("context_policy_sha256") != context_policy_sha256
        ):
            raise Phase8ExecutionError(f"duplicate or mismatched pair artifact: {path}")
        if payload.get("status") != "complete":
            raise Phase8ExecutionError(f"incomplete pair artifact cannot be resumed: {path}")
        for arm in ("base_3b", "phase7_lora_3b"):
            row = payload.get(arm)
            if (
                not isinstance(row, dict)
                or row.get("termination_reason") in {"infrastructure_error", "error"}
                or row.get("infrastructure_failure") is not None
            ):
                raise Phase8ExecutionError(f"invalid {arm} row in pair artifact: {path}")
        existing[key] = payload
    attempts: dict[str, dict[str, dict[str, Any]]] = {}
    attempts_dir = run_dir / "attempts"
    if attempts_dir.is_symlink():
        raise Phase8ExecutionError(f"refusing symlinked attempts directory: {attempts_dir}")
    if attempts_dir.is_dir():
        for path in sorted(attempts_dir.glob("*/*.json")):
            record = _read_run_json(path, run_dir)
            if record.get("run_id") != run_id or record.get("validation_manifest_sha256") != manifest_sha:
                raise Phase8ExecutionError(f"attempt artifact run identity/manifest mismatch: {path}")
            if (
                record.get("context_policy_version") != PHASE8_CONTEXT_POLICY_VERSION
                or record.get("context_policy_sha256") != context_policy_sha256
            ):
                raise Phase8ExecutionError(f"attempt artifact uses different context-policy provenance: {path}")
            arm = record.get("arm")
            if arm not in {"base_3b", "phase7_lora_3b"}:
                raise Phase8ExecutionError(f"invalid arm in attempt artifact: {path}")
            task_id = str(record.get("task_id", ""))
            index = record.get("rollout_index")
            if not task_id or not isinstance(index, int):
                raise Phase8ExecutionError(f"invalid pair key in attempt artifact: {path}")
            key = _pair_key(task_id, index)
            if path != attempts_dir / key / f"{arm}.json":
                raise Phase8ExecutionError(f"attempt artifact path disagrees with its identity: {path}")
            private_relative = record.get("private_context_path")
            private_sha = record.get("private_context_sha256")
            expected_private = Path("private_context") / key / f"{arm}.json"
            private_path = run_dir / expected_private
            if private_relative != expected_private.as_posix() or not isinstance(private_sha, str):
                raise Phase8ExecutionError(
                    f"attempt private context evidence is missing, mutable, or mismatched: {path}"
                )
            try:
                private_bytes = secure_read_private_log_immutable(private_path, root=run_dir)
            except TraceError as exc:
                raise Phase8ExecutionError(
                    f"attempt private context evidence is missing, mutable, or mismatched: {path}"
                ) from exc
            if hashlib.sha256(private_bytes).hexdigest() != private_sha:
                raise Phase8ExecutionError(f"attempt private context evidence hash mismatch: {path}")
            try:
                private_record = json.loads(private_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise Phase8ExecutionError(f"private context evidence is invalid JSON: {path}") from exc
            if not isinstance(private_record, dict):
                raise Phase8ExecutionError(f"private context evidence must be a JSON object: {path}")
            if (
                private_record.get("run_id") != run_id
                or private_record.get("attempt_id") != _attempt_id(run_id, task_id, index)
                or private_record.get("validation_manifest_sha256") != manifest_sha
                or private_record.get("context_policy_version") != PHASE8_CONTEXT_POLICY_VERSION
                or private_record.get("context_policy_sha256") != context_policy_sha256
                or private_record.get("task_id") != task_id
                or private_record.get("rollout_index") != index
                or private_record.get("sampling_seed") != record.get("sampling_seed")
                or private_record.get("arm") != arm
                or not isinstance(private_record.get("evidence"), dict)
            ):
                raise Phase8ExecutionError(f"private context evidence identity mismatch: {path}")
            try:
                public_prompt_observations = _validate_private_prompt_observations(private_record["evidence"])
            except Phase8ExecutionError as exc:
                raise Phase8ExecutionError(f"attempt private prompt evidence is invalid: {path}") from exc
            if record.get("prompt_observations") != public_prompt_observations:
                raise Phase8ExecutionError(f"attempt public/private prompt evidence mismatch: {path}")
            arm_attempts = attempts.setdefault(key, {})
            if arm in arm_attempts:
                raise Phase8ExecutionError(f"duplicate immutable attempt for {key}/{arm}")
            row = record.get("trace_row")
            if (
                record.get("status") != "complete"
                or not isinstance(row, dict)
                or record.get("attempt_id") != _attempt_id(run_id, task_id, index)
                or row.get("rollout_id") != _attempt_id(run_id, task_id, index)
                or row.get("termination_reason") in {"infrastructure_error", "error"}
                or row.get("infrastructure_failure") is not None
            ):
                raise Phase8ExecutionError(f"invalid attempt artifact cannot be resumed: {path}")
            arm_attempts[arm] = record
    return existing, attempts


def _write_pair(run_dir: Path, payload: dict[str, Any]) -> Path:
    path = run_dir / "pairs" / f"{_pair_key(payload['task_id'], payload['rollout_index'])}.json"
    content = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    try:
        return secure_atomic_write_bytes_beneath(path, content, root=run_dir, mode=0o644, replace=False)
    except FileExistsError as exc:
        raise Phase8ExecutionError(f"refusing to overwrite existing pair artifact: {path}") from exc


def _write_attempt(
    run_dir: Path,
    run_id: str,
    manifest_sha: str,
    arm: str,
    task_id: str,
    index: int,
    seed: int,
    row: dict[str, Any],
    *,
    context_policy_sha256: str,
    private_context_path: str,
    private_context_sha256: str,
    prompt_observations: list[dict[str, Any]],
) -> Path:
    attempts_dir = run_dir / "attempts"
    path = attempts_dir / _pair_key(task_id, index) / f"{arm}.json"
    record = {
        "run_id": run_id,
        "attempt_id": _attempt_id(run_id, task_id, index),
        "task_id": task_id,
        "rollout_index": index,
        "sampling_seed": seed,
        "arm": arm,
        "status": "complete",
        "validation_manifest_sha256": manifest_sha,
        "context_policy_version": PHASE8_CONTEXT_POLICY_VERSION,
        "context_policy_sha256": context_policy_sha256,
        "private_context_path": private_context_path,
        "private_context_sha256": private_context_sha256,
        "prompt_observations": prompt_observations,
        "trace_row": row,
    }
    content = (json.dumps(record, indent=2, sort_keys=True) + "\n").encode("utf-8")
    try:
        return secure_atomic_write_bytes_beneath(
            path,
            content,
            root=run_dir,
            mode=0o600,
            replace=False,
            directory_mode=0o700,
        )
    except FileExistsError as exc:
        raise Phase8ExecutionError(f"refusing to overwrite immutable attempt artifact: {path}") from exc


def _rebuild_public_traces(run_dir: Path, attempts: dict[str, dict[str, dict[str, Any]]]) -> None:
    for arm in ("base_3b", "phase7_lora_3b"):
        rows = [
            record["trace_row"]
            for _key, arm_attempts in sorted(attempts.items())
            if (record := arm_attempts.get(arm)) is not None
        ]
        path = run_dir / arm / "rollouts.jsonl"
        try:
            previous_bytes = secure_read_optional_bytes_beneath(path, root=run_dir)
        except TraceError as exc:
            raise Phase8ExecutionError(f"public trace path is unsafe: {path}") from exc
        if previous_bytes is not None:
            previous_rows = _parse_jsonl_bytes(previous_bytes, path)
            if len(previous_rows) > len(rows) or previous_rows != rows[: len(previous_rows)]:
                raise Phase8ExecutionError(f"public trace disagrees with immutable attempts: {path}")
            log.info("Verified existing public trace prefix before rebuilding %s", path)
        for row in rows:
            validate_row(row)
        content = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode("utf-8")
        secure_atomic_write_bytes_beneath(path, content, root=run_dir, mode=0o644, replace=True)


def _persist_failure(
    run_dir: Path,
    run_id: str,
    arm: str,
    outcome: RolloutOutcome,
    task_id: str,
    index: int,
    seed: int,
    *,
    context_policy_sha256: str,
    private_context_path: str,
    private_context_sha256: str,
) -> None:
    failure_path = run_dir / "infrastructure_failures.jsonl"
    record = {
        "run_id": run_id,
        "attempt_id": _attempt_id(run_id, task_id, index),
        "task_id": task_id,
        "rollout_index": index,
        "sampling_seed": seed,
        "arm": arm,
        "context_policy_version": PHASE8_CONTEXT_POLICY_VERSION,
        "context_policy_sha256": context_policy_sha256,
        "private_context_path": private_context_path,
        "private_context_sha256": private_context_sha256,
        "status": (
            "infrastructure_invalid" if outcome.infrastructure_failure is not None else "unscorable_execution_error"
        ),
        "infrastructure_failure": outcome.infrastructure_failure,
        "trace_row": outcome.row,
    }
    content = (json.dumps(record, sort_keys=True) + "\n").encode("utf-8")
    secure_append_bytes_beneath(failure_path, content, root=run_dir, mode=0o600)


def _check_row_identity(row: dict[str, Any], run_id: str, arm: str, task_id: str, index: int, seed: int) -> None:
    try:
        validate_row(row)
    except TraceError as exc:
        raise Phase8ExecutionError(f"rollout trace does not satisfy public schema v3: {exc}") from exc
    agent = row.get("agent", {})
    expected_checkpoint = CHECKPOINT_ID_BASE if arm == "base_3b" else CHECKPOINT_ID_LORA
    if (
        row.get("schema_version") != SCHEMA_VERSION
        or row.get("run_id") != run_id
        or row.get("rollout_id") != f"{run_id}__{task_id}__r{index:02d}"
        or row.get("task", {}).get("id") != task_id
        or row.get("task", {}).get("split") != "train"
        or agent.get("model") != BASE_MODEL_NAME
        or agent.get("checkpoint_id") != expected_checkpoint
        or agent.get("rollout_index") != index
        or agent.get("sampling_seed") != seed
        or agent.get("random_seed") != seed
        or agent.get("base_seed") != 42
        or agent.get("sampling_seed_derivation") != "sha256_u32_v1"
        or agent.get("seed_policy") != "per_rollout"
        or agent.get("prompt_config_version") != "baseline_phase6_v1"
        or agent.get("transport") != "direct"
    ):
        raise Phase8ExecutionError(f"rollout trace protocol identity mismatch for {arm}/{task_id}/{index}")
    if row.get("infrastructure_failure") is not None or row.get("termination_reason") == "error":
        raise Phase8ExecutionError(f"invalid trace cannot enter a completed pair: {arm}/{task_id}/{index}")
    token_usage = row.get("token_usage")
    if (
        not isinstance(token_usage, dict)
        or any(
            not isinstance(token_usage.get(field), int) or isinstance(token_usage.get(field), bool)
            for field in ("prompt", "completion", "total")
        )
        or token_usage["total"] != token_usage["prompt"] + token_usage["completion"]
    ):
        raise Phase8ExecutionError(f"exact token usage is unavailable for {arm}/{task_id}/{index}")


def run_evaluation(
    manifest: dict[str, Any],
    paths: dict[str, Path],
    *,
    pair_limit: int | None,
    resume: bool,
    run_id: str = RUN_ID,
    authorization_file: Path | None = None,
) -> dict[str, Any]:
    run_id = validate_run_id(run_id)
    if not resume and authorization_file is None:
        raise Phase8ExecutionError(
            "GPU inference requires an externally issued authorization file for inference; smoke authorization is not sufficient"
        )
    if (
        manifest.get("manifest_kind") != "phase8_train_only_validation_v3"
        or manifest.get("manifest_version") != 3
        or manifest.get("run_id") != run_id
    ):
        raise Phase8ExecutionError("Phase 8 v3 refuses v2 or unversioned validation evidence")
    try:
        verify_manifest(manifest)
    except Phase8ProtocolError as exc:
        raise Phase8ExecutionError(f"validation manifest or evaluation inputs are invalid: {exc}") from exc
    if not resume:
        _authorize_gpu0_inference(
            authorization_file,
            manifest,
            required_purpose=GPU_INFERENCE_AUTHORIZATION_PURPOSE,
        )
    context_policy = manifest.get("context_policy")
    if (
        not isinstance(context_policy, dict)
        or context_policy.get("version") != PHASE8_CONTEXT_POLICY_VERSION
        or context_policy.get("path") != PHASE8_CONTEXT_POLICY_RELATIVE
    ):
        raise Phase8ExecutionError("Phase 8 v3 context-policy provenance is missing or incompatible")
    context_policy_sha256 = context_policy.get("sha256")
    if (
        not isinstance(context_policy_sha256, str)
        or sha256_file(REPO_ROOT / PHASE8_CONTEXT_POLICY_RELATIVE) != context_policy_sha256
    ):
        raise Phase8ExecutionError("Phase 8 v3 context-policy hash does not match the frozen policy file")
    evaluation_inputs = manifest.get("evaluation_inputs")
    evaluation_inputs_sha256 = evaluation_inputs.get("sha256") if isinstance(evaluation_inputs, dict) else None
    if not isinstance(evaluation_inputs_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", evaluation_inputs_sha256) is None:
        raise Phase8ExecutionError("Phase 8 v3 evaluation-input fingerprint is missing or malformed")
    manifest_sha = sha256_file(MANIFEST_PATH)
    run_dir = output_root_for_run_id(run_id)
    pairs, attempts = _load_complete_pairs(
        run_dir,
        run_id,
        manifest_sha,
        context_policy_sha256,
        evaluation_inputs_sha256,
        resume=resume,
    )

    schedule = manifest["seed_schedule"]
    if pair_limit is not None and (pair_limit < 1 or pair_limit > len(schedule)):
        raise Phase8ExecutionError(f"--pair-limit must be within 1..{len(schedule)}")
    target_schedule = schedule[:pair_limit] if pair_limit is not None else schedule
    scheduled_keys = {_pair_key(str(entry["task_id"]), int(entry["rollout_index"])) for entry in target_schedule}
    if not set(pairs).issubset({_pair_key(str(e["task_id"]), int(e["rollout_index"])) for e in schedule}):
        raise Phase8ExecutionError("existing result contains pair keys absent from the frozen schedule")

    required_keys = {_pair_key(str(entry["task_id"]), int(entry["rollout_index"])) for entry in target_schedule}
    if not set(attempts).issubset({_pair_key(str(e["task_id"]), int(e["rollout_index"])) for e in schedule}):
        raise Phase8ExecutionError("existing attempt contains pair keys absent from the frozen schedule")
    schedule_by_key = {_pair_key(str(entry["task_id"]), int(entry["rollout_index"])): entry for entry in schedule}
    for key, payload in pairs.items():
        if set(attempts.get(key, {})) != {"base_3b", "phase7_lora_3b"}:
            raise Phase8ExecutionError(f"complete pair is missing immutable arm attempts: {key}")
        planned = schedule_by_key[key]
        if payload.get("sampling_seed") != planned["sampling_seed"]:
            raise Phase8ExecutionError(f"existing pair seed disagrees with frozen schedule: {key}")
        for arm in ("base_3b", "phase7_lora_3b"):
            if attempts[key][arm].get("trace_row") != payload[arm]:
                raise Phase8ExecutionError(f"pair artifact disagrees with immutable attempt: {key}/{arm}")
            _check_row_identity(
                payload[arm],
                run_id,
                arm,
                str(planned["task_id"]),
                int(planned["rollout_index"]),
                int(planned["sampling_seed"]),
            )
    for key, pair_attempts in attempts.items():
        planned = schedule_by_key[key]
        for arm, record in pair_attempts.items():
            if record.get("sampling_seed") != planned["sampling_seed"]:
                raise Phase8ExecutionError(f"existing attempt seed disagrees with frozen schedule: {key}/{arm}")
            _check_row_identity(
                record["trace_row"],
                run_id,
                arm,
                str(planned["task_id"]),
                int(planned["rollout_index"]),
                int(planned["sampling_seed"]),
            )
    for key, pair_attempts in attempts.items():
        if key in pairs:
            continue
        if set(pair_attempts) == {"base_3b", "phase7_lora_3b"}:
            base_record = pair_attempts["base_3b"]
            lora_record = pair_attempts["phase7_lora_3b"]
            if base_record["sampling_seed"] != lora_record["sampling_seed"] or base_record["sampling_seed"] != int(
                next(
                    item["sampling_seed"]
                    for item in schedule
                    if _pair_key(str(item["task_id"]), int(item["rollout_index"])) == key
                )
            ):
                raise Phase8ExecutionError(f"arm attempts are not seed-matched for {key}")
            pair = {
                "run_id": run_id,
                "task_id": base_record["task_id"],
                "rollout_index": base_record["rollout_index"],
                "sampling_seed": base_record["sampling_seed"],
                "validation_manifest_sha256": manifest_sha,
                "context_policy_version": PHASE8_CONTEXT_POLICY_VERSION,
                "context_policy_sha256": context_policy_sha256,
                "status": "complete",
                "base_3b": base_record["trace_row"],
                "phase7_lora_3b": lora_record["trace_row"],
            }
            _write_pair(run_dir, pair)
            pairs[key] = pair
        elif set(pair_attempts) - {"base_3b", "phase7_lora_3b"}:
            raise Phase8ExecutionError(f"attempt artifact has invalid arm keys for {key}")

    missing_schedule = [
        entry for entry in target_schedule if _pair_key(str(entry["task_id"]), int(entry["rollout_index"])) not in pairs
    ]
    task_ids = sorted({str(entry["task_id"]) for entry in missing_schedule})
    if task_ids:
        _authorize_gpu0_inference(
            authorization_file,
            manifest,
            required_purpose=GPU_INFERENCE_AUTHORIZATION_PURPOSE,
        )
        from envs.coding_env.session import find_task

        # Resolve all selected train tasks and tokenizer data before loading the model.
        tasks = {task_id: find_task(task_id, split="train") for task_id in task_ids}
        tokenizer, cfg = _load_tokenizer_and_config(manifest, run_id)
        if cfg.seed != 42 or cfg.seed_policy != "per_rollout":
            raise Phase8ExecutionError("runtime seed policy differs from frozen schedule")
        import torch

        engine, sampling_params_type, adapter_request = _load_engine(
            manifest,
            paths,
            authorization_file=authorization_file,
        )
        _install_heldout_path_denial()

    for entry in missing_schedule:
        task_id = str(entry["task_id"])
        index = int(entry["rollout_index"])
        seed = int(entry["sampling_seed"])
        key = _pair_key(task_id, index)
        pair_attempts = attempts.setdefault(key, {})
        for arm in ("base_3b", "phase7_lora_3b"):
            if arm in pair_attempts:
                previous = pair_attempts[arm]
                if previous.get("sampling_seed") != seed:
                    raise Phase8ExecutionError(f"existing arm attempt seed mismatch for {key}/{arm}")
                continue

            task = tasks[task_id]
            client = _make_adapter(engine, sampling_params_type, arm, adapter_request, torch)
            rollout_id = f"{run_id}__{task_id}__r{index:02d}"
            outcome = run_one_rollout(
                cfg=cfg,
                client=client,
                task=task,
                rollout_id=rollout_id,
                rollout_index=index,
                deadline=time.monotonic() + cfg.timeout_s_per_rollout,
                tokenizer=tokenizer,
                checkpoint_id=CHECKPOINT_ID_BASE if arm == "base_3b" else CHECKPOINT_ID_LORA,
            )
            if outcome.infrastructure_failure is not None or outcome.row.get("termination_reason") == "error":
                private_path, private_sha = _write_private_context_evidence(
                    run_dir,
                    run_id,
                    manifest_sha,
                    context_policy_sha256,
                    arm,
                    task_id,
                    index,
                    seed,
                    outcome,
                )
                _persist_failure(
                    run_dir,
                    run_id,
                    arm,
                    outcome,
                    task_id,
                    index,
                    seed,
                    context_policy_sha256=context_policy_sha256,
                    private_context_path=private_path,
                    private_context_sha256=private_sha,
                )
                raise Phase8ExecutionError(
                    f"invalid rollout; evidence saved; stop without retry: {arm}/{task_id}/{index}"
                )
            try:
                _check_row_identity(outcome.row, run_id, arm, task_id, index, seed)
            except Phase8ExecutionError:
                private_path, private_sha = _write_private_context_evidence(
                    run_dir,
                    run_id,
                    manifest_sha,
                    context_policy_sha256,
                    arm,
                    task_id,
                    index,
                    seed,
                    outcome,
                )
                _persist_failure(
                    run_dir,
                    run_id,
                    arm,
                    outcome,
                    task_id,
                    index,
                    seed,
                    context_policy_sha256=context_policy_sha256,
                    private_context_path=private_path,
                    private_context_sha256=private_sha,
                )
                raise
            private_path, private_sha = _write_private_context_evidence(
                run_dir,
                run_id,
                manifest_sha,
                context_policy_sha256,
                arm,
                task_id,
                index,
                seed,
                outcome,
            )
            record_path = _write_attempt(
                run_dir,
                run_id,
                manifest_sha,
                arm,
                task_id,
                index,
                seed,
                outcome.row,
                context_policy_sha256=context_policy_sha256,
                private_context_path=private_path,
                private_context_sha256=private_sha,
                prompt_observations=_validate_private_prompt_observations(outcome.private_context_evidence),
            )
            pair_attempts[arm] = {
                "task_id": task_id,
                "rollout_index": index,
                "sampling_seed": seed,
                "arm": arm,
                "status": "complete",
                "validation_manifest_sha256": manifest_sha,
                "context_policy_version": PHASE8_CONTEXT_POLICY_VERSION,
                "context_policy_sha256": context_policy_sha256,
                "trace_row": outcome.row,
                "path": str(record_path),
            }
            _rebuild_public_traces(run_dir, attempts)

        pair = {
            "run_id": run_id,
            "task_id": task_id,
            "rollout_index": index,
            "sampling_seed": seed,
            "validation_manifest_sha256": manifest_sha,
            "context_policy_version": PHASE8_CONTEXT_POLICY_VERSION,
            "context_policy_sha256": context_policy_sha256,
            "status": "complete",
            "base_3b": pair_attempts["base_3b"]["trace_row"],
            "phase7_lora_3b": pair_attempts["phase7_lora_3b"]["trace_row"],
        }
        _write_pair(run_dir, pair)
        pairs[key] = pair

    complete_pairs = [payload for key, payload in pairs.items() if key in scheduled_keys]
    if {_pair_key(payload["task_id"], payload["rollout_index"]) for payload in complete_pairs} != required_keys:
        raise Phase8ExecutionError("planned evaluation range is missing complete arm pairs")

    after_checkpoint_hash = sha256_tree(paths["adapter"])
    if after_checkpoint_hash != manifest["adapter"]["sha256"]:
        raise Phase8ExecutionError("Phase 7 adapter checkpoint changed during evaluation")
    summary = {
        "run_id": run_id,
        "validation_manifest_sha256": manifest_sha,
        "context_policy_version": PHASE8_CONTEXT_POLICY_VERSION,
        "context_policy_sha256": context_policy_sha256,
        "planned_pair_count": len(target_schedule),
        "completed_pair_count": len(complete_pairs),
        "arm_rows": {arm: _public_trace_row_count(run_dir, arm) for arm in ("base_3b", "phase7_lora_3b")},
        "checkpoint_sha256_after": after_checkpoint_hash,
        "inference_only": True,
        "heldout_enabled": False,
        "final_effect_available": len(target_schedule) == len(schedule) and len(complete_pairs) == len(schedule),
    }
    if summary["final_effect_available"]:
        analysis_rows = []
        secondary: dict[str, dict[str, list[float]]] = {
            "base_3b": {"solved": [], "pass_fraction": [], "turns": [], "tool_calls": [], "completion_tokens": []},
            "phase7_lora_3b": {
                "solved": [],
                "pass_fraction": [],
                "turns": [],
                "tool_calls": [],
                "completion_tokens": [],
            },
        }
        gate_counts = {"base_3b": 0, "phase7_lora_3b": 0}
        ordered_pairs = sorted(complete_pairs, key=lambda pair: (pair["task_id"], pair["rollout_index"]))
        for pair in ordered_pairs:
            for arm in ("base_3b", "phase7_lora_3b"):
                row = pair[arm]
                result_block = row["result"]
                analysis_rows.append(
                    {
                        "task_id": pair["task_id"],
                        "rollout_index": pair["rollout_index"],
                        "arm": arm,
                        "reward": result_block["reward"],
                        "infrastructure_status": "valid",
                    }
                )
                secondary[arm]["solved"].append(float(result_block["reward"] == 1.0))
                secondary[arm]["pass_fraction"].append(float(result_block["pass_fraction"]))
                secondary[arm]["turns"].append(float(row["turns"]["turns_used"]))
                secondary[arm]["tool_calls"].append(float(row["budgets"]["tool_calls_used"]))
                completion_tokens = row["token_usage"]["completion"]
                secondary[arm]["completion_tokens"].append(float(completion_tokens))
                gate_counts[arm] += bool(result_block["gates"])
        analysis = paired_task_analysis(analysis_rows)
        analysis["secondary_metrics"] = {
            arm: {metric: sum(values) / len(values) for metric, values in metrics.items()}
            for arm, metrics in secondary.items()
        }
        analysis["safety_gate_rates"] = {arm: gate_counts[arm] / len(ordered_pairs) for arm in gate_counts}
        analysis["safety_gate_rates_require_protocol_review"] = True
        _write_run_json_atomic(
            run_dir,
            run_dir / "paired_analysis.json",
            analysis,
            replace=True,
        )
        summary["paired_analysis_path"] = str(run_dir / "paired_analysis.json")
    _write_run_json_atomic(
        run_dir,
        run_dir / "evaluation_progress.json",
        summary,
        replace=True,
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--run-id",
        type=_arg_run_id,
        default=RUN_ID,
        help="safe, unique run identity; default preserves legacy name",
    )
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument(
        "--execute-inference",
        action="store_true",
        help="request inference execution (still blocked until separate GPU authorization is granted)",
    )
    parser.add_argument(
        "--authorization-file",
        type=Path,
        default=None,
        help="user-issued gpuusers authorization artifact bound to this exact evaluation",
    )
    parser.add_argument("--require-clean-git", action="store_true")
    parser.add_argument("--pair-limit", type=int, default=None, help="execute a prefix of the frozen pair schedule")
    parser.add_argument("--resume", action="store_true", help="reuse complete pairs; never retry invalid rows")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_id = validate_run_id(args.run_id)
    if args.preflight_only and args.execute_inference:
        raise Phase8ExecutionError("--preflight-only and --execute-inference are mutually exclusive")
    if not args.preflight_only and not args.execute_inference:
        raise Phase8ExecutionError("GPU inference requires explicit --execute-inference authorization")
    if args.execute_inference and args.authorization_file is None:
        raise Phase8ExecutionError("--execute-inference also requires --authorization-file")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if args.require_clean_git:
        _git_status_clean()
    if args.execute_inference:
        authorization_manifest_bytes = secure_read_optional_bytes_beneath(MANIFEST_PATH, root=REPO_ROOT)
        if authorization_manifest_bytes is None:
            raise Phase8ExecutionError("validation manifest is missing from the evaluation checkout")
        try:
            authorization_manifest = json.loads(authorization_manifest_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise Phase8ExecutionError("validation manifest is not valid UTF-8 JSON") from exc
        if not isinstance(authorization_manifest, dict):
            raise Phase8ExecutionError("validation manifest must be a JSON object")
        _authorize_gpu0_inference(
            args.authorization_file,
            authorization_manifest,
            required_purpose=GPU_INFERENCE_AUTHORIZATION_PURPOSE,
        )
    if args.execute_inference:
        manifest, _paths = _check_host_preconditions(
            authorization_file=args.authorization_file,
            required_purpose=GPU_INFERENCE_AUTHORIZATION_PURPOSE,
        )
    else:
        manifest, _paths = _check_host_preconditions()
    if args.preflight_only:
        print(
            json.dumps(
                {
                    "preflight": "passed",
                    "run_id": run_id,
                    "task_count": len(manifest["task_ids"]),
                    "planned_pairs": len(manifest["seed_schedule"]),
                    "heldout_enabled": False,
                    "model": BASE_MODEL_NAME,
                    "revision": BASE_MODEL_REVISION,
                    "no_model_loaded": True,
                },
                indent=2,
            )
        )
        return 0
    if args.pair_limit is not None and args.pair_limit < len(manifest["seed_schedule"]) and not args.resume:
        log.info("partial execution requested; output is not a final Phase 8 result")
    # All preflight reads, hash checks, seal checks and task allowlist checks have
    # completed. From this point on the runtime cannot open or enumerate the sealed tree.
    _install_heldout_path_denial()
    result = run_evaluation(
        manifest,
        _paths,
        pair_limit=args.pair_limit,
        resume=args.resume,
        run_id=run_id,
        authorization_file=args.authorization_file,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
