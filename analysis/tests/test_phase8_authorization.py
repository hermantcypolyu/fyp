from __future__ import annotations

import json
import os
import stat

import pytest

from scripts import evaluate_phase8 as evaluator
from scripts.issue_phase8_user_authorization import issue_authorization

try:
    import grp
except ImportError:  # POSIX-only; grp-using tests are skipif-gated below.
    grp = None  # type: ignore[assignment]

EVALUATION_COMMIT = "a" * 40
MANIFEST_SHA256 = "b" * 64
INPUTS_SHA256 = "c" * 64
SOURCE_SHA256 = "d" * 64
CHECKPOINT_SHA256 = "e" * 64


def _authorization_record() -> dict:
    return {
        "schema": evaluator.GPU_AUTHORIZATION_SCHEMA,
        "approved": True,
        "evaluation_commit": EVALUATION_COMMIT,
        "evaluator_source_sha256": SOURCE_SHA256,
        "run_id": evaluator.RUN_ID,
        "validation_manifest_sha256": MANIFEST_SHA256,
        "evaluation_inputs_sha256": INPUTS_SHA256,
        "base_model_revision": evaluator.BASE_MODEL_REVISION,
        "adapter_checkpoint_sha256": CHECKPOINT_SHA256,
        "gpu_index": 0,
        "purpose": evaluator.GPU_INFERENCE_AUTHORIZATION_PURPOSE,
        "authorization_mode": "non_root_user",
        "authorized_uid": os.geteuid() if hasattr(os, "geteuid") else 1000,
        "authorized_group": evaluator.GPU_AUTHORIZATION_GROUP,
        "operator_approval": "Approved for the bound Phase 8 v3 inference run.",
    }


def _validate(record: dict) -> None:
    evaluator._validate_gpu_authorization_record(
        record,
        evaluation_commit=EVALUATION_COMMIT,
        evaluator_source_sha256=SOURCE_SHA256,
        run_id=evaluator.RUN_ID,
        manifest_sha256=MANIFEST_SHA256,
        evaluation_inputs_sha256=INPUTS_SHA256,
        base_model_revision=evaluator.BASE_MODEL_REVISION,
        adapter_checkpoint_sha256=CHECKPOINT_SHA256,
        required_purpose=evaluator.GPU_INFERENCE_AUTHORIZATION_PURPOSE,
    )


def test_authorization_record_accepts_exact_operator_approved_binding():
    _validate(_authorization_record())


def test_smoke_authorization_accepts_only_smoke_scope():
    record = _authorization_record()
    record["purpose"] = evaluator.GPU_SMOKE_AUTHORIZATION_PURPOSE
    evaluator._validate_gpu_authorization_record(
        record,
        evaluation_commit=EVALUATION_COMMIT,
        evaluator_source_sha256=SOURCE_SHA256,
        run_id=evaluator.RUN_ID,
        manifest_sha256=MANIFEST_SHA256,
        evaluation_inputs_sha256=INPUTS_SHA256,
        base_model_revision=evaluator.BASE_MODEL_REVISION,
        adapter_checkpoint_sha256=CHECKPOINT_SHA256,
        required_purpose=evaluator.GPU_SMOKE_AUTHORIZATION_PURPOSE,
    )


def test_smoke_authorization_is_rejected_by_full_evaluator():
    record = _authorization_record()
    record["purpose"] = evaluator.GPU_SMOKE_AUTHORIZATION_PURPOSE
    with pytest.raises(evaluator.Phase8ExecutionError, match="purpose"):
        _validate(record)


def test_full_evaluation_authorization_is_rejected_by_smoke_scope():
    record = _authorization_record()
    with pytest.raises(evaluator.Phase8ExecutionError, match="purpose"):
        evaluator._validate_gpu_authorization_record(
            record,
            evaluation_commit=EVALUATION_COMMIT,
            evaluator_source_sha256=SOURCE_SHA256,
            run_id=evaluator.RUN_ID,
            manifest_sha256=MANIFEST_SHA256,
            evaluation_inputs_sha256=INPUTS_SHA256,
            base_model_revision=evaluator.BASE_MODEL_REVISION,
            adapter_checkpoint_sha256=CHECKPOINT_SHA256,
            required_purpose=evaluator.GPU_SMOKE_AUTHORIZATION_PURPOSE,
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("evaluation_commit", "d" * 40, "evaluation_commit"),
        ("evaluator_source_sha256", "f" * 64, "evaluator_source_sha256"),
        ("run_id", "phase8_train_validation_3b_paired_v3", "run_id"),
        ("validation_manifest_sha256", "e" * 64, "validation_manifest_sha256"),
        ("evaluation_inputs_sha256", "f" * 64, "evaluation_inputs_sha256"),
        ("base_model_revision", "different-revision", "base_model_revision"),
        ("adapter_checkpoint_sha256", "f" * 64, "adapter_checkpoint_sha256"),
        ("gpu_index", 1, "GPU index 0"),
        ("purpose", "phase8_training", "purpose"),
    ],
)
def test_authorization_rejects_mismatched_binding(field, value, message):
    record = _authorization_record()
    record[field] = value
    with pytest.raises(evaluator.Phase8ExecutionError, match=message):
        _validate(record)


@pytest.mark.parametrize(
    "record",
    [
        None,
        {},
        {**_authorization_record(), "approved": False},
        {key: value for key, value in _authorization_record().items() if key != "operator_approval"},
        {**_authorization_record(), "extra": "not permitted"},
    ],
)
def test_authorization_rejects_missing_or_invalid_evidence(record):
    with pytest.raises(evaluator.Phase8ExecutionError, match="authorization"):
        _validate(record)


def test_stale_authorization_schema_is_rejected():
    record = _authorization_record()
    record["schema"] = "phase8_gpu_authorization_v1"
    with pytest.raises(evaluator.Phase8ExecutionError, match="authorization schema"):
        _validate(record)


def test_legacy_mutable_authorization_flag_cannot_grant_gpu_access(monkeypatch):
    monkeypatch.setattr(evaluator, "GPU0_INFERENCE_AUTHORIZATION_GRANTED", True, raising=False)

    with pytest.raises(evaluator.Phase8ExecutionError, match="externally issued authorization"):
        evaluator._load_engine({}, {}, authorization_file=None)
    with pytest.raises(evaluator.Phase8ExecutionError, match="externally issued authorization"):
        evaluator.run_evaluation({}, {}, pair_limit=1, resume=False)


def test_cli_inference_flag_without_external_authorization_is_rejected(monkeypatch):
    monkeypatch.setattr("sys.argv", ["evaluate_phase8.py", "--execute-inference"])

    with pytest.raises(evaluator.Phase8ExecutionError, match="--authorization-file"):
        evaluator.main()


def test_repository_local_authorization_artifact_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluator, "REPO_ROOT", tmp_path)
    artifact = tmp_path / "authorization.json"
    artifact.write_text(json.dumps(_authorization_record()), encoding="utf-8")

    with pytest.raises(evaluator.Phase8ExecutionError, match="outside the evaluation repository"):
        evaluator._read_user_issued_authorization(artifact)


def test_unauthorized_gpu_host_check_reaches_no_cuda_probe(monkeypatch):
    def forbidden_cuda_probe():
        pytest.fail("CUDA/PyTorch probe reached before authorization")

    monkeypatch.setattr(evaluator, "torch_available", forbidden_cuda_probe)
    with pytest.raises(evaluator.Phase8ExecutionError, match="external authorization"):
        evaluator._check_host_preconditions(
            authorization_file=None,
            required_purpose=evaluator.GPU_SMOKE_AUTHORIZATION_PURPOSE,
        )


@pytest.mark.skipif(os.name != "posix", reason="user authorization trust boundary requires POSIX")
def test_user_writable_parent_cannot_issue_authorization(tmp_path, monkeypatch):
    monkeypatch.setattr(grp, "getgrnam", lambda _name: type("Group", (), {"gr_gid": os.getgid()})())
    monkeypatch.setattr(os, "getgroups", lambda: [os.getgid()])
    parent = tmp_path / "user-writable-parent"
    parent.mkdir(mode=0o777)
    parent.chmod(0o777)
    artifact = parent / "authorization.json"
    artifact.write_text(json.dumps(_authorization_record()), encoding="utf-8")
    artifact.chmod(0o400)

    with pytest.raises(evaluator.Phase8ExecutionError, match="user-owned and non-writable"):
        evaluator._read_user_issued_authorization(artifact)


@pytest.mark.skipif(os.name != "posix", reason="user authorization trust boundary requires POSIX")
def test_user_authorization_reader_accepts_secure_user_owned_file(tmp_path, monkeypatch):
    monkeypatch.setattr(grp, "getgrnam", lambda _name: type("Group", (), {"gr_gid": os.getgid()})())
    monkeypatch.setattr(os, "getgroups", lambda: [os.getgid()])
    parent = tmp_path / "authorization-dir"
    parent.mkdir(mode=0o700)
    artifact = parent / "authorization.json"
    artifact.write_text(json.dumps(_authorization_record()), encoding="utf-8")
    artifact.chmod(0o400)

    assert evaluator._read_user_issued_authorization(artifact) == _authorization_record()


def test_non_root_authorization_requires_explicit_identity_binding():
    record = _authorization_record()
    record["authorized_uid"] = None
    with pytest.raises(evaluator.Phase8ExecutionError, match="authorized user identity"):
        _validate(record)


def test_non_root_authorization_requires_gpuusers_group():
    record = _authorization_record()
    record["authorized_group"] = "users"
    with pytest.raises(evaluator.Phase8ExecutionError, match="GPU authorization group"):
        _validate(record)


@pytest.mark.skipif(os.name != "posix", reason="user authorization trust boundary requires POSIX")
def test_non_root_authorization_rejects_different_uid():
    record = _authorization_record()
    record["authorized_uid"] = os.geteuid() + 1
    with pytest.raises(evaluator.Phase8ExecutionError, match="different user"):
        _validate(record)


@pytest.mark.skipif(os.name != "posix", reason="user authorization trust boundary requires POSIX")
def test_user_authorization_issuer_creates_bound_0400_artifact(tmp_path, monkeypatch):
    monkeypatch.setattr(grp, "getgrnam", lambda _name: type("Group", (), {"gr_gid": os.getgid()})())
    monkeypatch.setattr(os, "getgroups", lambda: [os.getgid()])
    monkeypatch.setattr(evaluator, "_git_status_clean", lambda: None)
    monkeypatch.setattr(evaluator, "verify_manifest", lambda _manifest: None)
    manifest = {
        "run_id": evaluator.RUN_ID,
        "evaluation_inputs": {"sha256": INPUTS_SHA256},
        "base_model": {"revision": evaluator.BASE_MODEL_REVISION},
        "adapter": {"sha256": CHECKPOINT_SHA256},
    }
    manifest_bytes = json.dumps(manifest, separators=(",", ":")).encode()
    monkeypatch.setattr(evaluator, "secure_read_optional_bytes_beneath", lambda *_a, **_k: manifest_bytes)
    monkeypatch.setattr(
        evaluator,
        "_execution_provenance",
        lambda: {
            "git_commit": EVALUATION_COMMIT,
            "source_sha256": {"scripts/evaluate_phase8.py": SOURCE_SHA256},
        },
    )
    monkeypatch.setattr(evaluator, "REPO_ROOT", tmp_path / "repo")
    evaluator.REPO_ROOT.mkdir()
    destination = tmp_path / "auth" / "authorization.json"
    path = issue_authorization(
        destination,
        purpose=evaluator.GPU_SMOKE_AUTHORIZATION_PURPOSE,
        operator_approval="approved by authorized operator",
    )
    assert path == destination
    assert stat.S_IMODE(path.stat().st_mode) == 0o400
    issued = json.loads(path.read_text())
    assert issued["authorized_uid"] == os.geteuid()
    assert issued["run_id"] == evaluator.RUN_ID
    assert issued["evaluator_source_sha256"] == SOURCE_SHA256
    assert issued["base_model_revision"] == evaluator.BASE_MODEL_REVISION
    assert issued["adapter_checkpoint_sha256"] == CHECKPOINT_SHA256
