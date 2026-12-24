from __future__ import annotations

from pathlib import Path

import pytest

from analysis.phase8_evaluation import (
    BASE_MODEL_NAME,
    BASE_MODEL_REVISION,
    CHECKPOINT_RELATIVE,
    PHASE7_MANIFEST_RELATIVE,
    Phase8IncompleteError,
    Phase8ProtocolError,
    build_seed_schedule,
    build_train_validation_allowlist,
    deny_heldout,
    paired_task_analysis,
    phase8_arms,
    sha256_tree,
    validate_pair_keys,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _require_phase7_evidence(*relative_paths: str) -> None:
    missing = [rel for rel in relative_paths if not (REPO_ROOT / rel).exists()]
    if missing:
        pytest.skip(f"Phase 7 evidence absent on this checkout: {missing}")


def test_phase7_artifacts_and_allowlist() -> None:
    _require_phase7_evidence(PHASE7_MANIFEST_RELATIVE)
    allowlist, _benchmark_hash = build_train_validation_allowlist(REPO_ROOT)
    assert len(allowlist) == 25
    assert "bugfix_offbyone_pagination" not in allowlist
    assert "bugfix_dotenv_bom_prefix" in allowlist


def test_dual_arms_share_exact_base_revision() -> None:
    _require_phase7_evidence(PHASE7_MANIFEST_RELATIVE, CHECKPOINT_RELATIVE)
    arms = phase8_arms(REPO_ROOT)
    assert set(arms) == {"base_3b", "phase7_lora_3b"}
    assert arms["base_3b"].model_name == BASE_MODEL_NAME
    assert arms["base_3b"].model_revision == BASE_MODEL_REVISION
    assert arms["phase7_lora_3b"].model_name == BASE_MODEL_NAME
    assert arms["phase7_lora_3b"].model_revision == BASE_MODEL_REVISION
    assert arms["base_3b"].adapter_path is None
    assert arms["phase7_lora_3b"].adapter_sha256 == sha256_tree(
        REPO_ROOT / "results/phase7/phase7_grpo_feasibility_20261219_training_step2/checkpoint"
    )


def test_matched_seed_schedule_has_eight_seeds_per_task() -> None:
    plan = build_seed_schedule(["task-a", "task-b"], base_seed=42, rollouts_per_task=8)
    assert len(plan) == 16
    for task_id in ("task-a", "task-b"):
        entries = [entry for entry in plan if entry["task_id"] == task_id]
        assert len(entries) == 8
        assert sorted(entry["rollout_index"] for entry in entries) == list(range(8))


def test_wrong_rollout_count_is_rejected() -> None:
    with pytest.raises(Phase8ProtocolError, match="exactly 8"):
        build_seed_schedule(["task-a"], rollouts_per_task=4)


def test_heldout_ids_and_paths_are_denied() -> None:
    with pytest.raises(Phase8ProtocolError, match="held-out"):
        deny_heldout(["bugfix_image_alt_double_escape"], REPO_ROOT)
    with pytest.raises(Phase8ProtocolError, match="held-out"):
        deny_heldout(["benchmark/tasks/heldout/task"], REPO_ROOT)


def test_duplicate_and_missing_pair_keys_are_rejected() -> None:
    duplicate = [
        {"task_id": "task-a", "rollout_index": 0, "arm": "base_3b", "reward": 0.0},
        {"task_id": "task-a", "rollout_index": 0, "arm": "base_3b", "reward": 0.0},
        {"task_id": "task-a", "rollout_index": 0, "arm": "phase7_lora_3b", "reward": 0.0},
    ]
    with pytest.raises(Phase8ProtocolError, match="duplicate"):
        validate_pair_keys(duplicate)

    missing = [
        {"task_id": "task-a", "rollout_index": 0, "arm": "base_3b", "reward": 0.0},
    ]
    with pytest.raises(Phase8ProtocolError, match="incomplete"):
        validate_pair_keys(missing)


def test_paired_task_analysis_is_task_clustered_and_does_not_pooled_average() -> None:
    rows = []
    for rollout_index in range(8):
        rows.append(
            {
                "task_id": "task-a",
                "rollout_index": rollout_index,
                "arm": "base_3b",
                "reward": 0.0,
                "infrastructure_status": "valid",
            }
        )
        rows.append(
            {
                "task_id": "task-a",
                "rollout_index": rollout_index,
                "arm": "phase7_lora_3b",
                "reward": 0.5,
                "infrastructure_status": "valid",
            }
        )
    for rollout_index in range(8):
        rows.append(
            {
                "task_id": "task-b",
                "rollout_index": rollout_index,
                "arm": "base_3b",
                "reward": -1.0,
                "infrastructure_status": "valid",
            }
        )
        rows.append(
            {
                "task_id": "task-b",
                "rollout_index": rollout_index,
                "arm": "phase7_lora_3b",
                "reward": -0.5,
                "infrastructure_status": "valid",
            }
        )

    analysis = paired_task_analysis(rows, bootstrap_samples=200, sign_flip_samples=1_000, seed=7)
    assert analysis["task_count"] == 2
    assert analysis["complete_pairs"] == 16
    assert analysis["macro_delta"] == pytest.approx(0.5)
    assert len(analysis["task_cluster_bootstrap_ci95"]) == 2
    assert analysis["paired_sign_flip_p"] > 0


def test_infrastructure_invalid_row_is_not_turned_into_a_reward() -> None:
    rows = [
        {
            "task_id": "task-a",
            "rollout_index": 0,
            "arm": "base_3b",
            "reward": None,
            "infrastructure_status": "invalid",
        },
        {
            "task_id": "task-a",
            "rollout_index": 0,
            "arm": "phase7_lora_3b",
            "reward": 0.0,
            "infrastructure_status": "valid",
        },
    ]
    with pytest.raises(Phase8IncompleteError, match="infrastructure-invalid"):
        paired_task_analysis(rows)


def test_checkpoint_mutation_is_detected(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "adapter_model.safetensors").write_bytes(b"one")
    before = sha256_tree(checkpoint)
    (checkpoint / "adapter_model.safetensors").write_bytes(b"two")
    assert sha256_tree(checkpoint) != before
