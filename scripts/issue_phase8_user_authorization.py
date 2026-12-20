#!/usr/bin/env python
"""Create an explicit non-root Phase 8 authorization artifact for the current user."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
from pathlib import Path

from scripts import evaluate_phase8 as evaluator


def _group_membership() -> None:
    import grp

    try:
        group = grp.getgrnam(evaluator.GPU_AUTHORIZATION_GROUP)
    except KeyError as exc:
        raise evaluator.Phase8ExecutionError(
            f"required GPU authorization group is unavailable: {evaluator.GPU_AUTHORIZATION_GROUP}"
        ) from exc
    if group.gr_gid not in set(os.getgroups()) | {os.getgid()}:
        raise evaluator.Phase8ExecutionError(f"current user is not a member of {evaluator.GPU_AUTHORIZATION_GROUP}")


def _secure_parent(path: Path) -> None:
    if path == Path("/") or not path.is_absolute() or ".." in path.parts:
        raise evaluator.Phase8ExecutionError("authorization destination must be an absolute path without traversal")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.stat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) & 0o077:
        raise evaluator.Phase8ExecutionError("authorization parent must be user-owned and mode 0700")


def issue_authorization(destination: Path, *, purpose: str, operator_approval: str) -> Path:
    if purpose not in {
        evaluator.GPU_SMOKE_AUTHORIZATION_PURPOSE,
        evaluator.GPU_INFERENCE_AUTHORIZATION_PURPOSE,
    }:
        raise evaluator.Phase8ExecutionError("unsupported Phase 8 authorization purpose")
    if not operator_approval.strip():
        raise evaluator.Phase8ExecutionError("operator approval must be non-empty")
    if os.name != "posix" or not hasattr(os, "geteuid"):
        raise evaluator.Phase8ExecutionError("non-root authorization requires POSIX user identity")
    _group_membership()
    destination = destination.expanduser()
    if destination.is_dir() or destination.name in {"", ".", ".."}:
        raise evaluator.Phase8ExecutionError("authorization destination must be a file path")
    try:
        destination.relative_to(evaluator.REPO_ROOT)
    except ValueError:
        pass
    else:
        raise evaluator.Phase8ExecutionError("authorization must be stored outside the evaluation repository")
    _secure_parent(destination.parent)
    evaluator._git_status_clean()
    manifest_bytes = evaluator.secure_read_optional_bytes_beneath(
        evaluator.MANIFEST_PATH,
        root=evaluator.REPO_ROOT,
    )
    if manifest_bytes is None:
        raise evaluator.Phase8ExecutionError("validation manifest is missing")
    try:
        manifest = json.loads(manifest_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise evaluator.Phase8ExecutionError("validation manifest is invalid JSON") from exc
    if not isinstance(manifest, dict):
        raise evaluator.Phase8ExecutionError("validation manifest must be a JSON object")
    evaluator.verify_manifest(manifest)
    inputs = manifest.get("evaluation_inputs")
    inputs_sha = inputs.get("sha256") if isinstance(inputs, dict) else None
    if not isinstance(inputs_sha, str):
        raise evaluator.Phase8ExecutionError("evaluation-input digest is missing from the manifest")
    run_id = evaluator.validate_run_id(manifest.get("run_id"))
    base_model = manifest.get("base_model")
    model_revision = base_model.get("revision") if isinstance(base_model, dict) else None
    adapter = manifest.get("adapter")
    checkpoint_sha = adapter.get("sha256") if isinstance(adapter, dict) else None
    provenance = evaluator._execution_provenance()
    evaluator_source_sha256 = provenance.get("source_sha256", {}).get("scripts/evaluate_phase8.py")
    if not isinstance(model_revision, str) or not model_revision:
        raise evaluator.Phase8ExecutionError("base-model revision is missing from the manifest")
    if not isinstance(checkpoint_sha, str) or re.fullmatch(r"[0-9a-f]{64}", checkpoint_sha) is None:
        raise evaluator.Phase8ExecutionError("adapter checkpoint SHA-256 is missing from the manifest")
    if not isinstance(evaluator_source_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", evaluator_source_sha256) is None:
        raise evaluator.Phase8ExecutionError("evaluator source SHA-256 is missing from provenance")
    record = {
        "schema": evaluator.GPU_AUTHORIZATION_SCHEMA,
        "approved": True,
        "authorization_mode": "non_root_user",
        "authorized_uid": os.geteuid(),
        "authorized_group": evaluator.GPU_AUTHORIZATION_GROUP,
        "evaluation_commit": provenance["git_commit"],
        "evaluator_source_sha256": evaluator_source_sha256,
        "run_id": run_id,
        "validation_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "evaluation_inputs_sha256": inputs_sha,
        "base_model_revision": model_revision,
        "adapter_checkpoint_sha256": checkpoint_sha,
        "gpu_index": 0,
        "purpose": purpose,
        "operator_approval": operator_approval.strip(),
    }
    payload = (json.dumps(record, sort_keys=True, indent=2) + "\n").encode("utf-8")
    if len(payload) > 65_536:
        raise evaluator.Phase8ExecutionError("authorization artifact exceeds the 64 KiB limit")
    try:
        fd = os.open(
            destination,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0),
            0o400,
        )
    except FileExistsError as exc:
        raise evaluator.Phase8ExecutionError("authorization destination already exists; refusing overwrite") from exc
    try:
        os.write(fd, payload)
        os.fchmod(fd, 0o400)
        os.fsync(fd)
    finally:
        os.close(fd)
    evaluator._read_user_issued_authorization(destination)
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorization-file", type=Path, required=True)
    parser.add_argument(
        "--purpose",
        choices=(evaluator.GPU_SMOKE_AUTHORIZATION_PURPOSE, evaluator.GPU_INFERENCE_AUTHORIZATION_PURPOSE),
        required=True,
    )
    parser.add_argument("--operator-approval", required=True)
    args = parser.parse_args(argv)
    print(issue_authorization(args.authorization_file, purpose=args.purpose, operator_approval=args.operator_approval))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
