from __future__ import annotations

import json
import os

import pytest

from scripts import evaluate_phase8 as evaluator

EVALUATION_COMMIT = "a" * 40
MANIFEST_SHA256 = "b" * 64
INPUTS_SHA256 = "c" * 64


def _authorization_record() -> dict:
    return {
        "schema": evaluator.GPU_AUTHORIZATION_SCHEMA,
        "approved": True,
        "evaluation_commit": EVALUATION_COMMIT,
        "validation_manifest_sha256": MANIFEST_SHA256,
        "evaluation_inputs_sha256": INPUTS_SHA256,
        "gpu_index": 0,
        "purpose": evaluator.GPU_INFERENCE_AUTHORIZATION_PURPOSE,
        "operator_approval": "Approved for the bound Phase 8 v3 inference run.",
    }


def _validate(record: dict) -> None:
    evaluator._validate_gpu_authorization_record(
        record,
        evaluation_commit=EVALUATION_COMMIT,
        manifest_sha256=MANIFEST_SHA256,
        evaluation_inputs_sha256=INPUTS_SHA256,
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
        manifest_sha256=MANIFEST_SHA256,
        evaluation_inputs_sha256=INPUTS_SHA256,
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
            manifest_sha256=MANIFEST_SHA256,
            evaluation_inputs_sha256=INPUTS_SHA256,
            required_purpose=evaluator.GPU_SMOKE_AUTHORIZATION_PURPOSE,
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("evaluation_commit", "d" * 40, "evaluation_commit"),
        ("validation_manifest_sha256", "e" * 64, "validation_manifest_sha256"),
        ("evaluation_inputs_sha256", "f" * 64, "evaluation_inputs_sha256"),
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
        evaluator._read_root_issued_authorization(artifact)


def test_unauthorized_gpu_host_check_reaches_no_cuda_probe(monkeypatch):
    def forbidden_cuda_probe():
        pytest.fail("CUDA/PyTorch probe reached before authorization")

    monkeypatch.setattr(evaluator, "torch_available", forbidden_cuda_probe)
    with pytest.raises(evaluator.Phase8ExecutionError, match="external authorization"):
        evaluator._check_host_preconditions(
            authorization_file=None,
            required_purpose=evaluator.GPU_SMOKE_AUTHORIZATION_PURPOSE,
        )


@pytest.mark.skipif(
    os.name != "posix" or os.geteuid() != 0,
    reason="root-owned authorization trust boundary requires a POSIX root-owned test environment",
)
def test_user_writable_parent_cannot_issue_authorization(tmp_path):
    artifact = tmp_path / "authorization.json"
    artifact.write_text(json.dumps(_authorization_record()), encoding="utf-8")

    with pytest.raises(evaluator.Phase8ExecutionError, match="root-owned and non-writable"):
        evaluator._read_root_issued_authorization(artifact)
