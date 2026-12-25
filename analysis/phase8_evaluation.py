"""CPU-only Phase 8A validation, protocol, and paired-analysis helpers."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from analysis.sampling_seeds import (
    plan_seeds,
)

BASE_MODEL_NAME = "Qwen/Qwen2.5-Coder-3B-Instruct"
BASE_MODEL_REVISION = "488639f1ff808d1d3d0ba301aef8c11461451ec5"
PHASE8_RUN_ID = "phase8_train_validation_3b_paired_v3_retry1"
PHASE8_CONTEXT_POLICY_VERSION = "phase8_structured_context_v1"
PHASE8_CONTEXT_POLICY_RELATIVE = "configs/eval/phase8_context_policy.json"
EXPECTED_ADAPTER_SHA256 = "073e609435a14d7edcd53974028714b61dd5eb4f63398d1fd0376a5d1e3b388b"
EXPECTED_PHASE7_MANIFEST_SHA256 = "697671afc1b5d72e24adb1a27e4c1a324c98dbc5cd2c23d63f879f53fe2207c6"
PHASE7_MANIFEST_RELATIVE = "results/phase7/phase7_grpo_feasibility_20261219_input_manifest_6093454.json"
CHECKPOINT_RELATIVE = "results/phase7/phase7_grpo_feasibility_20261219_training_step2/checkpoint"


class Phase8ProtocolError(RuntimeError):
    """A Phase 8 precondition is missing or inconsistent."""


class Phase8IncompleteError(Phase8ProtocolError):
    """A complete paired result is unavailable because infrastructure invalidated a row."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_tree(path: Path) -> str:
    if not path.is_dir():
        raise Phase8ProtocolError(f"checkpoint directory missing: {path}")
    digest = hashlib.sha256()
    files = sorted(child for child in path.rglob("*") if child.is_file())
    if not files:
        raise Phase8ProtocolError(f"checkpoint directory is empty: {path}")
    for child in files:
        digest.update(str(child.relative_to(path)).encode("utf-8"))
        with child.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def verify_phase7_artifacts(repo_root: Path) -> dict[str, object]:
    manifest_path = repo_root / PHASE7_MANIFEST_RELATIVE
    checkpoint_path = repo_root / CHECKPOINT_RELATIVE
    if not manifest_path.is_file():
        raise Phase8ProtocolError(f"missing Phase 7 input manifest: {manifest_path}")
    manifest_sha = sha256_file(manifest_path)
    if manifest_sha != EXPECTED_PHASE7_MANIFEST_SHA256:
        raise Phase8ProtocolError(
            f"Phase 7 input manifest SHA-256 mismatch: expected {EXPECTED_PHASE7_MANIFEST_SHA256}, got {manifest_sha}"
        )
    checkpoint_sha = sha256_tree(checkpoint_path)
    if checkpoint_sha != EXPECTED_ADAPTER_SHA256:
        raise Phase8ProtocolError(
            f"Phase 7 adapter checkpoint SHA-256 mismatch: expected {EXPECTED_ADAPTER_SHA256}, got {checkpoint_sha}"
        )
    for required in ("adapter_config.json", "adapter_model.safetensors"):
        if not (checkpoint_path / required).is_file():
            raise Phase8ProtocolError(f"Phase 7 checkpoint is missing {required}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    model = manifest.get("model", {})
    if model.get("name") != BASE_MODEL_NAME or model.get("revision") != BASE_MODEL_REVISION:
        raise Phase8ProtocolError("Phase 7 manifest model identity/revision mismatch")
    task_id = manifest.get("group", {}).get("task_id")
    if not isinstance(task_id, str) or not task_id:
        raise Phase8ProtocolError("Phase 7 manifest does not identify the training-used task")
    return {
        "manifest_sha256": manifest_sha,
        "checkpoint_sha256": checkpoint_sha,
        "training_task_ids": [task_id],
    }


def build_train_validation_allowlist(
    repo_root: Path, *, excluded_task_ids: Iterable[str] | None = None
) -> tuple[list[str], str]:
    train_root = repo_root / "benchmark" / "tasks" / "train"
    if not train_root.is_dir():
        raise Phase8ProtocolError(f"train task directory missing: {train_root}")
    if excluded_task_ids is None:
        excluded = set(verify_phase7_artifacts(repo_root)["training_task_ids"])
    else:
        excluded = set(excluded_task_ids)
    allowlist: list[str] = []
    task_hashes: dict[str, str] = {}
    for task_dir in sorted(path for path in train_root.iterdir() if path.is_dir()):
        task_yaml = task_dir / "task.yaml"
        if not task_yaml.is_file():
            continue
        if not task_yaml.resolve().is_relative_to(train_root.resolve()):
            raise Phase8ProtocolError(f"train task symlink escapes train split: {task_yaml}")
        task_id = task_dir.name
        if task_id in excluded:
            continue
        if task_id.startswith("."):
            continue
        allowlist.append(task_id)
        task_hashes[task_id] = sha256_file(task_yaml)
    if not allowlist:
        raise Phase8ProtocolError("validation allowlist is empty")
    benchmark_digest = hashlib.sha256()
    for task_id in allowlist:
        benchmark_digest.update(task_id.encode("utf-8"))
        benchmark_digest.update(task_hashes[task_id].encode("ascii"))
    return allowlist, benchmark_digest.hexdigest()


def deny_heldout(task_ids: Iterable[str], repo_root: Path) -> None:
    train_root = (repo_root / "benchmark" / "tasks" / "train").resolve()
    for task_id in set(task_ids):
        value = str(task_id)
        if not value or Path(value).name != value or value in {".", ".."} or "heldout" in value.lower():
            raise Phase8ProtocolError(f"held-out task ID/path denied: {value!r}")
        candidate = train_root / value
        task_yaml = candidate / "task.yaml"
        if (
            candidate.parent != train_root
            or not task_yaml.is_file()
            or not task_yaml.resolve().is_relative_to(train_root)
        ):
            raise Phase8ProtocolError(f"held-out or non-allowlisted task denied: {value!r}")


def build_seed_schedule(
    task_ids: Sequence[str], base_seed: int = 42, rollouts_per_task: int = 8
) -> list[dict[str, object]]:
    if rollouts_per_task != 8:
        raise Phase8ProtocolError("Phase 8 requires exactly 8 matched rollout seeds per task")
    plan = plan_seeds(base_seed, list(task_ids), rollouts_per_task)
    plan_by_arm = []
    for entry in plan:
        plan_by_arm.append(
            {
                "task_id": entry["task_id"],
                "rollout_index": entry["rollout_index"],
                "sampling_seed": entry["sampling_seed"],
            }
        )
    return plan_by_arm


@dataclass(frozen=True)
class Phase8Arm:
    arm_id: str
    model_name: str
    model_revision: str
    adapter_path: str | None
    adapter_sha256: str | None


def phase8_arms(repo_root: Path) -> dict[str, Phase8Arm]:
    artifacts = verify_phase7_artifacts(repo_root)
    checkpoint = repo_root / CHECKPOINT_RELATIVE
    return {
        "base_3b": Phase8Arm(
            arm_id="base_3b",
            model_name=BASE_MODEL_NAME,
            model_revision=BASE_MODEL_REVISION,
            adapter_path=None,
            adapter_sha256=None,
        ),
        "phase7_lora_3b": Phase8Arm(
            arm_id="phase7_lora_3b",
            model_name=BASE_MODEL_NAME,
            model_revision=BASE_MODEL_REVISION,
            adapter_path=str(checkpoint),
            adapter_sha256=str(artifacts["checkpoint_sha256"]),
        ),
    }


def validate_pair_keys(rows: Iterable[Mapping[str, object]]) -> dict[str, dict[str, object]]:
    pairs: dict[str, dict[str, object]] = {}
    for row in rows:
        task_id = str(row.get("task_id", ""))
        rollout_index = row.get("rollout_index")
        arm = str(row.get("arm", ""))
        if not task_id or not isinstance(rollout_index, int) or arm not in {"base_3b", "phase7_lora_3b"}:
            raise Phase8ProtocolError("invalid Phase 8 pair row")
        key = f"{task_id}:{rollout_index}"
        pair = pairs.setdefault(key, {})
        if arm in pair:
            raise Phase8ProtocolError(f"duplicate paired row: {key}/{arm}")
        pair[arm] = row
    required_arms = {"base_3b", "phase7_lora_3b"}
    for key, pair in pairs.items():
        if set(pair) != required_arms:
            raise Phase8ProtocolError(f"incomplete paired evaluation for {key}: {sorted(pair)}")
    return pairs


def _row_reward(row: Mapping[str, object]) -> float:
    if row.get("infrastructure_status") != "valid":
        raise Phase8ProtocolError("infrastructure-invalid row cannot be analysed")
    reward = row.get("reward")
    if isinstance(reward, bool) or not isinstance(reward, (int, float)):
        raise Phase8ProtocolError("reward_v1 must be numeric")
    value = float(reward)
    if not math.isfinite(value) or value < -1.0 or value > 1.0:
        raise Phase8ProtocolError("reward_v1 is outside [-1, 1] or non-finite")
    return value


def paired_task_analysis(
    rows: Iterable[Mapping[str, object]],
    *,
    bootstrap_samples: int = 10_000,
    sign_flip_samples: int = 100_000,
    seed: int = 42,
) -> dict[str, object]:
    row_list = list(rows)
    invalid_count = sum(row.get("infrastructure_status") != "valid" for row in row_list)
    if invalid_count:
        raise Phase8IncompleteError(
            f"{invalid_count} infrastructure-invalid Phase 8 row(s); incomplete pairs cannot be analysed"
        )
    pairs = validate_pair_keys(row_list)
    grouped: dict[str, dict[str, list[float]]] = {}
    for pair in pairs.values():
        task_id = str(pair["base_3b"]["task_id"])
        grouped.setdefault(task_id, {"base_3b": [], "phase7_lora_3b": []})
        grouped[task_id]["base_3b"].append(_row_reward(pair["base_3b"]))
        grouped[task_id]["phase7_lora_3b"].append(_row_reward(pair["phase7_lora_3b"]))

    task_table: list[dict[str, object]] = []
    deltas: list[float] = []
    for task_id in sorted(grouped):
        base = grouped[task_id]["base_3b"]
        lora = grouped[task_id]["phase7_lora_3b"]
        base_mean = sum(base) / len(base)
        lora_mean = sum(lora) / len(lora)
        delta = lora_mean - base_mean
        deltas.append(delta)
        task_table.append(
            {
                "task_id": task_id,
                "base_mean_reward": base_mean,
                "lora_mean_reward": lora_mean,
                "task_delta": delta,
            }
        )
    if not deltas:
        raise Phase8ProtocolError("no complete paired task rows")
    macro_delta = sum(deltas) / len(deltas)

    rng = random.Random(seed)
    bootstraps = []
    for _ in range(bootstrap_samples):
        sample = [deltas[rng.randrange(len(deltas))] for _ in deltas]
        bootstraps.append(sum(sample) / len(sample))
    bootstraps.sort()
    ci_low = bootstraps[max(0, math.floor(0.025 * (bootstrap_samples - 1)))]
    ci_high = bootstraps[min(bootstrap_samples - 1, math.ceil(0.975 * (bootstrap_samples - 1)))]

    observed = abs(macro_delta)
    exceedances = 0
    for _ in range(sign_flip_samples):
        flipped = sum(delta if rng.random() < 0.5 else -delta for delta in deltas) / len(deltas)
        if abs(flipped) >= observed:
            exceedances += 1
    sign_flip_p = (exceedances + 1) / (sign_flip_samples + 1)
    median = sorted(deltas)[len(deltas) // 2]

    return {
        "task_table": task_table,
        "macro_delta": macro_delta,
        "median_task_delta": median,
        "task_cluster_bootstrap_ci95": [ci_low, ci_high],
        "paired_sign_flip_p": sign_flip_p,
        "complete_pairs": len(pairs),
        "task_count": len(deltas),
        "infrastructure_invalid_count": 0,
    }
