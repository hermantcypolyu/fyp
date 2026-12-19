"""Fail-closed verification for the Phase 7 public/private input pair.

This module has no torch dependency.  It is deliberately run before importing
the model stack or touching CUDA.  The public v3 rows identify the episode and
reward.  The owner-only sidecar carries the exact sampled token IDs and
behaviour-policy log probabilities.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from training.phase7_guards import (
    PERMITTED_MODEL_NAME,
    PERMITTED_MODEL_REVISION,
    Phase7Violation,
    normalise_for_guard,
    validate_rollout_group,
)
from training.private_trace import (
    PrivateTraceError,
    adapt_public_and_private,
    read_private_training_jsonl,
)
from training.rollout_adapter import InvalidRolloutError


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_sha256(value: Mapping[str, Any]) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def read_public_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise Phase7Violation(f"{path}:{line_number}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise Phase7Violation(f"{path}:{line_number}: public rollout is not an object")
            rows.append(row)
    if not rows:
        raise Phase7Violation(f"{path}: no public rollout rows")
    return rows


def _resolve_recorded_path(manifest_path: Path, recorded: Any, supplied: Path | None) -> Path:
    if not isinstance(recorded, str) or not recorded:
        raise Phase7Violation("manifest source path is missing")
    recorded_path = Path(recorded)
    if not recorded_path.is_absolute():
        recorded_path = (manifest_path.parent / recorded_path).resolve()
    else:
        recorded_path = recorded_path.resolve()
    if supplied is not None and recorded_path != supplied.resolve():
        raise Phase7Violation(f"manifest path {recorded_path} does not match supplied path {supplied.resolve()}")
    return recorded_path


def _require_equal(actual: Any, expected: Any, label: str) -> None:
    if actual != expected:
        raise Phase7Violation(f"manifest {label} mismatch: expected {expected!r}, got {actual!r}")


def verify_phase7_manifest(
    manifest_path: Path,
    *,
    rollouts_path: Path | None = None,
    training_traces_path: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], dict[str, Any]], dict[str, Any]]:
    """Verify both files and return rows, private records, and the manifest.

    Every check that can be decided from disk happens here.  A caller can safely
    invoke this before importing ``torch`` and before loading a model.
    """
    manifest_path = Path(manifest_path).resolve()
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise Phase7Violation(f"cannot read Phase 7 input manifest {manifest_path}") from exc
    if not isinstance(manifest, dict) or manifest.get("manifest_kind") != "phase7_training_input":
        raise Phase7Violation("input manifest is not a phase7_training_input manifest")
    source = manifest.get("source_run")
    group = manifest.get("group")
    model = manifest.get("model")
    if not isinstance(source, Mapping) or not isinstance(group, Mapping) or not isinstance(model, Mapping):
        raise Phase7Violation("manifest source_run, group and model objects are required")
    _require_equal(model.get("name"), PERMITTED_MODEL_NAME, "model name")
    _require_equal(model.get("revision"), PERMITTED_MODEL_REVISION, "model revision")
    if model.get("seven_b_prohibited") is not True or model.get("one_point_five_b_prohibited") is not True:
        raise Phase7Violation("manifest must explicitly prohibit 7B and 1.5B models")
    execution = manifest.get("execution")
    if not isinstance(execution, Mapping):
        raise Phase7Violation("manifest execution object is required")
    _require_equal(execution.get("iterations"), 1, "iterations")
    _require_equal(execution.get("expected_optimizer_steps"), 1, "optimizer steps")
    for flag in (
        "lora_only",
        "existing_adapter_prohibited",
        "rollout_generation_disabled",
        "evaluation_generation_disabled",
        "heldout_evaluation_disabled",
        "multi_iteration_prohibited",
    ):
        if execution.get(flag) is not True:
            raise Phase7Violation(f"manifest execution.{flag} must be true")
    protocol = manifest.get("protocol")
    if not isinstance(protocol, Mapping):
        raise Phase7Violation("manifest protocol object is required")
    for field in (
        "temperature",
        "top_p",
        "learning_rate",
        "clip_epsilon",
        "max_grad_norm",
        "lora_rank",
        "lora_alpha",
        "weight_decay",
    ):
        if field not in protocol:
            raise Phase7Violation(f"manifest protocol.{field} is missing")
    if protocol["weight_decay"] != 0.001 or protocol.get("weight_decay_decision_required") is not False:
        raise Phase7Violation("Phase 7 requires approved protocol weight_decay=0.001")
    if protocol["temperature"] != 1.0 or protocol["top_p"] != 1.0:
        raise Phase7Violation("Phase 7 sampling must be explicitly pinned to temperature=1.0 and top_p=1.0")

    public_path = _resolve_recorded_path(
        manifest_path,
        source.get("rollouts_path"),
        rollouts_path,
    )
    private_path = _resolve_recorded_path(
        manifest_path,
        source.get("training_traces_path"),
        training_traces_path,
    )
    if not public_path.is_file() or not private_path.is_file():
        raise Phase7Violation("manifest input artifact is missing")
    _require_equal(file_sha256(public_path), source.get("rollouts_sha256"), "public rollout SHA-256")
    _require_equal(file_sha256(private_path), source.get("training_traces_sha256"), "private trace SHA-256")

    rows = read_public_jsonl(public_path)
    if len(rows) != source.get("rollouts_line_count"):
        raise Phase7Violation("public rollout line count differs from manifest")
    private_records = read_private_training_jsonl(private_path)
    if len(private_records) != source.get("training_trace_count"):
        raise Phase7Violation("private training trace count differs from manifest")

    flat = normalise_for_guard(rows)
    ordered_flat = sorted(flat, key=lambda row: row["rollout_index"])
    expected_rewards = group.get("rewards")
    if not isinstance(expected_rewards, list) or not expected_rewards:
        raise Phase7Violation("manifest group rewards are missing")
    validate_rollout_group(
        ordered_flat,
        expected_task_id=group.get("task_id"),
        expected_rewards=tuple(float(value) for value in expected_rewards),
        require_identity=True,
    )

    run_ids = {row.get("run_id") for row in rows}
    if len(run_ids) != 1 or not isinstance(next(iter(run_ids)), str):
        raise Phase7Violation("public rollouts must have one non-empty run_id")
    _require_equal(next(iter(run_ids)), source.get("run_id"), "source run_id")
    task_ids = {row.get("task", {}).get("id") for row in rows}
    _require_equal(task_ids, {group.get("task_id")}, "task identity")
    if any(row.get("task", {}).get("split") != "train" for row in rows):
        raise Phase7Violation("held-out rollout entered the Phase 7 training group")

    ordered_pairs = sorted(zip(flat, rows, strict=True), key=lambda pair: pair[0]["rollout_index"])
    manifest_rows = group.get("rows")
    if not isinstance(manifest_rows, list) or len(manifest_rows) != len(rows):
        raise Phase7Violation("manifest per-rollout identity list has the wrong length")
    for position, (flat_row, public_row) in enumerate(ordered_pairs):
        if not isinstance(manifest_rows[position], Mapping):
            raise Phase7Violation("manifest per-rollout identity is not an object")
        expected = manifest_rows[position]
        _require_equal(expected.get("position"), position, f"group row {position} position")
        _require_equal(expected.get("rollout_index"), flat_row["rollout_index"], f"group row {position} index")
        _require_equal(expected.get("rollout_id"), public_row.get("rollout_id"), f"group row {position} rollout_id")
        _require_equal(expected.get("row_sha256"), canonical_json_sha256(public_row), f"group row {position} hash")
        _require_equal(expected.get("reward"), float(flat_row["reward"]), f"group row {position} reward")
        private_key = (public_row["run_id"], public_row["rollout_id"])
        if private_key not in private_records:
            raise Phase7Violation(f"private training trace missing for {private_key!r}")
        private = private_records[private_key]
        _require_equal(private.get("task_id"), public_row["task"]["id"], f"private task {position}")
        _require_equal(private.get("model"), PERMITTED_MODEL_NAME, f"private model {position}")
        _require_equal(private.get("model_revision"), PERMITTED_MODEL_REVISION, f"private revision {position}")
        _require_equal(private.get("sampling", {}).get("seed"), expected.get("sampling_seed"), f"seed {position}")
        if private.get("sampling", {}).get("temperature") != group.get("sampling_temperature", 1.0):
            raise Phase7Violation(f"sampling temperature mismatch at group row {position}")
        if private.get("sampling", {}).get("top_p") != group.get("sampling_top_p", 1.0):
            raise Phase7Violation(f"sampling top_p mismatch at group row {position}")
        if private.get("sampling", {}).get("seed") != public_row.get("agent", {}).get("sampling_seed"):
            raise Phase7Violation(f"public/private sampling seed mismatch at group row {position}")

    try:
        samples = [
            adapt_public_and_private(public_row, private_records[(public_row["run_id"], public_row["rollout_id"])])
            for _, public_row in ordered_pairs
        ]
    except (InvalidRolloutError, PrivateTraceError, KeyError) as exc:
        raise Phase7Violation(f"training input adapter rejected a verified pair: {exc}") from exc
    if len(samples) != len(rows):
        raise Phase7Violation("not every public rollout has an adapted private training sample")
    return rows, private_records, manifest
