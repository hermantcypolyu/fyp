from __future__ import annotations

import json
import os
import stat

import pytest

from training.private_trace import (
    PrivateTraceError,
    adapt_public_and_private,
    extract_authentic_turn,
    make_rollout_record,
    make_turn_record,
    read_private_training_jsonl,
    write_private_training_jsonl,
)

MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct"
REVISION = "488639f1ff808d1d3d0ba301aef8c11461451ec5"


def make_response() -> dict:
    return {
        "prompt_token_ids": [10, 11],
        "generation_token_ids": [20, 21],
        "generation_log_probs": [-0.1, -0.2],
    }


def make_record() -> dict:
    turn = make_turn_record(make_response(), turn_index=0, action_type="tool_call", action_name="read_file")
    return make_rollout_record(
        run_id="run",
        rollout_id="run__task__r00",
        task_id="task",
        model=MODEL,
        model_revision=REVISION,
        prompt_config_version="prompt-v1",
        tools_version="tools-v1",
        temperature=1.0,
        top_p=1.0,
        seed=42,
        turns=[turn],
    )


def test_exact_token_payload_is_extracted():
    assert extract_authentic_turn(make_response())["generation_token_ids"] == [20, 21]


def test_text_and_usage_without_token_ids_is_rejected():
    with pytest.raises(PrivateTraceError, match="Refusing to reconstruct"):
        extract_authentic_turn({"usage": {"completion_tokens": 2}, "choices": [{"message": {"content": "text"}}]})


def test_openai_per_token_logprob_payload_requires_prompt_ids():
    response = {"prompt_token_ids": [1], "content": [{"token_id": 2, "logprob": -0.2}]}
    assert extract_authentic_turn(response)["generation_token_ids"] == [2]


@pytest.mark.skipif(os.name != "posix", reason="owner-only permission narrowing uses os.fchmod (POSIX-only)")
def test_private_trace_is_owner_only_and_round_trips(tmp_path):
    path = tmp_path / "training_traces.jsonl"
    write_private_training_jsonl([make_record()], path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    loaded = read_private_training_jsonl(path)
    assert loaded[("run", "run__task__r00")]["turns"][0]["generation_log_probs"] == [-0.1, -0.2]


def test_duplicate_private_identity_is_rejected(tmp_path):
    path = tmp_path / "training_traces.jsonl"
    record = make_record()
    path.write_text(json.dumps(record) + "\n" + json.dumps(record) + "\n", encoding="utf-8")
    with pytest.raises(PrivateTraceError, match="duplicate"):
        read_private_training_jsonl(path)


def test_private_trace_reader_rejects_broad_permissions(tmp_path):
    path = tmp_path / "training_traces.jsonl"
    path.write_text(json.dumps(make_record()) + "\n", encoding="utf-8")
    path.chmod(0o644)
    with pytest.raises(PrivateTraceError, match="mode"):
        read_private_training_jsonl(path)


def test_public_private_adapter_joins_without_modifying_public_schema():
    record = make_record()
    public = {
        "run_id": "run",
        "rollout_id": "run__task__r00",
        "task": {"id": "task", "split": "train"},
        "result": {"reward": 0.0, "submitted": True},
        "error": None,
    }
    sample = adapt_public_and_private(public, record)
    assert sample.turns[0].generation_token_ids == (20, 21)
    assert "generation_token_ids" not in public
