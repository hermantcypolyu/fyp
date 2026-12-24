from __future__ import annotations

import json
import os

import pytest

from scripts.build_phase7_input_manifest import build_manifest
from training.phase7_guards import Phase7Violation
from training.phase7_manifest import verify_phase7_manifest
from training.private_trace import make_rollout_record, make_turn_record, write_private_training_jsonl

MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct"
REVISION = "488639f1ff808d1d3d0ba301aef8c11461451ec5"


def make_rows() -> list[dict]:
    return [
        {
            "schema_version": "3",
            "run_id": "phase6m_test",
            "rollout_id": f"phase6m_test__task__r{index:02d}",
            "task": {"id": "bugfix_offbyone_pagination", "split": "train"},
            "agent": {
                "model": MODEL,
                "rollout_index": index,
                "sampling_seed": 1000 + index,
                "prompt_config_version": "baseline_phase6_v1",
            },
            "result": {"reward": reward, "submitted": reward == 0.0},
            "error": None,
            "versions": {"repo_commit": "14eaf8f4420d0818f3eded599cc909710c9beb92"},
        }
        for index, reward in enumerate((0.0, -1.0, -1.0, -1.0))
    ]


def write_pair(tmp_path):
    rows = make_rows()
    public = tmp_path / "rollouts.jsonl"
    public.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    private = tmp_path / "training_traces.jsonl"
    records = []
    for row in rows:
        records.append(
            make_rollout_record(
                run_id=row["run_id"],
                rollout_id=row["rollout_id"],
                task_id=row["task"]["id"],
                model=MODEL,
                model_revision=REVISION,
                prompt_config_version="baseline_phase6_v1",
                tools_version="coding_env_tools_v3",
                temperature=1.0,
                top_p=1.0,
                seed=row["agent"]["sampling_seed"],
                turns=[
                    make_turn_record(
                        {"prompt_token_ids": [1, 2], "generation_token_ids": [3], "generation_log_probs": [-0.1]},
                        turn_index=0,
                        action_type="tool_call",
                        action_name="read_file",
                    )
                ],
            )
        )
    write_private_training_jsonl(records, private)
    return public, private


@pytest.mark.skipif(os.name != "posix", reason="owner-only permission narrowing uses os.fchmod (POSIX-only)")
def test_manifest_round_trip_verifies_hashes_and_adapter_pair(tmp_path):
    public, private = write_pair(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(build_manifest(public, training_traces_path=private), indent=2),
        encoding="utf-8",
    )
    rows, private_records, manifest = verify_phase7_manifest(
        manifest_path,
        rollouts_path=public,
        training_traces_path=private,
    )
    assert len(rows) == 4
    assert len(private_records) == 4
    assert manifest["protocol"]["weight_decay"] == 0.001


@pytest.mark.skipif(os.name != "posix", reason="owner-only permission narrowing uses os.fchmod (POSIX-only)")
def test_manifest_rejects_changed_public_reward(tmp_path):
    public, private = write_pair(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(build_manifest(public, training_traces_path=private), indent=2),
        encoding="utf-8",
    )
    rows = [json.loads(line) for line in public.read_text().splitlines()]
    rows[0]["result"]["reward"] = -1.0
    public.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    with pytest.raises(Phase7Violation, match="SHA-256"):
        verify_phase7_manifest(manifest_path, rollouts_path=public, training_traces_path=private)


@pytest.mark.skipif(os.name != "posix", reason="owner-only permission narrowing uses os.fchmod (POSIX-only)")
def test_manifest_rejects_duplicate_seed_before_adapter(tmp_path):
    public, private = write_pair(tmp_path)
    rows = [json.loads(line) for line in public.read_text().splitlines()]
    rows[1]["agent"]["sampling_seed"] = rows[0]["agent"]["sampling_seed"]
    public.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="sampling_seed"):
        build_manifest(public, training_traces_path=private)
