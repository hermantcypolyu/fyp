from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from types import SimpleNamespace

import yaml

from analysis.trace import Timer, build_row
from scripts import collect_baseline_rollouts as collector
from scripts import evaluate_phase8 as evaluator

REPO_ROOT = Path(__file__).resolve().parents[2]


class FakeSamplingParams:
    def __init__(self, **kwargs):
        self.values = kwargs


class FakeTorch:
    def __init__(self):
        self.inference_calls = 0

    def inference_mode(self):
        self.inference_calls += 1
        return _InferenceContext()


class _InferenceContext:
    def __enter__(self):
        return None

    def __exit__(self, *_exc):
        return False


class FakeEngine:
    def __init__(self):
        self.calls = []

    def chat(self, messages, **kwargs):
        self.calls.append((copy.deepcopy(messages), kwargs))
        completion = SimpleNamespace(text="completed", token_ids=[1])
        request_output = SimpleNamespace(prompt_token_ids=[2], outputs=[completion])
        return [request_output]


def test_dual_arm_routing_shares_sampling_and_uses_inference_mode():
    engine = FakeEngine()
    torch = FakeTorch()
    adapter_request = object()
    for arm in ("base_3b", "phase7_lora_3b"):
        adapter = evaluator._make_adapter(engine, FakeSamplingParams, arm, adapter_request, torch)
        adapter.create_chat_completion(
            model=evaluator.BASE_MODEL_NAME,
            messages=[{"role": "user", "content": "same prompt"}],
            temperature=1.0,
            top_p=1.0,
            max_tokens=1024,
            seed=123,
        )

    base_kwargs = engine.calls[0][1]
    lora_kwargs = engine.calls[1][1]
    assert set(base_kwargs) == {"sampling_params", "use_tqdm"}
    assert lora_kwargs["lora_request"] is adapter_request
    assert (
        base_kwargs["sampling_params"].values
        == lora_kwargs["sampling_params"].values
        == {
            "temperature": 1.0,
            "top_p": 1.0,
            "max_tokens": 1024,
            "seed": 123,
            "logprobs": None,
        }
    )
    assert torch.inference_calls == 2
    assert engine.calls[0][0] == engine.calls[1][0]


def test_heldout_path_denial_normalizes_absolute_and_traversal_paths():
    heldout = REPO_ROOT / "benchmark/tasks/heldout/task-a/task.yaml"
    assert evaluator._is_denied_heldout_path(str(heldout))
    assert evaluator._is_denied_heldout_path("benchmark/tasks/heldout/task-a/task.yaml")
    assert evaluator._is_denied_heldout_path("benchmark/tasks/heldout/../heldout/task-a/task.yaml")
    assert not evaluator._is_denied_heldout_path("benchmark/tasks/train/task-a/task.yaml")


def test_trace_identity_uses_v3_fields_without_extending_public_schema():
    task = SimpleNamespace(
        id="task-a",
        split="train",
        category="bug_fix",
        difficulty="easy",
        n_tests=1,
        data={"constraints": {}, "provenance": {}},
    )
    result = SimpleNamespace(
        reward=0.0,
        pass_fraction=0.0,
        passed=0,
        collected=1,
        floor_tests=0,
        gates=[],
        submitted=False,
    )
    row = build_row(
        run_id="phase8-test",
        rollout_id="task-a-r00",
        task=task,
        result=result,
        tool_calls=[],
        timer=Timer.start(),
        model=evaluator.BASE_MODEL_NAME,
        checkpoint_id="phase7-one-step-lora",
        random_seed=123,
        base_seed=42,
        sampling_seed=123,
        sampling_seed_derivation="sha256_u32_v1",
        rollout_index=0,
        seed_policy="per_rollout",
        prompt_config_version="baseline_phase6_v1",
        transport="direct",
        token_usage={"prompt": 1, "completion": 1, "total": 2},
        turns_used=0,
    )

    evaluator._check_row_identity(row, "phase7_lora_3b", "task-a", 0, 123)
    assert "model_revision" not in row["agent"]
    assert "tools_version" not in row["agent"]


def test_rollouts_use_fresh_sessions_and_never_prompt_with_verifier_output(monkeypatch):
    raw = yaml.safe_load((REPO_ROOT / "configs/eval/baseline_phase6.yaml").read_text(encoding="utf-8"))
    raw["server"]["backend"] = "native_vllm"
    cfg = collector.BaselineConfig(raw)
    sessions = []

    class FakeSession:
        max_turns = 2
        done = False

        def __init__(self):
            self.sandbox = SimpleNamespace(
                toolbox=SimpleNamespace(
                    submitted=False,
                    n_calls=0,
                    max_tool_calls=8,
                    log=[],
                ),
                repo_dir=Path("/tmp/phase8-test-sandbox"),
            )
            sessions.append(self)

        def tool(self, _name, _arguments):
            self.sandbox.toolbox.n_calls += 1
            return {"output": "VISIBLE_TOOL_OUTPUT", "done": False}

        def grade(self):
            return SimpleNamespace(
                submitted=False,
                hidden_test_output="SECRET_HIDDEN_VERIFIER_OUTPUT",
            )

        def close(self):
            return None

    monkeypatch.setattr(collector, "EpisodeSession", SimpleNamespace(open=lambda _task: FakeSession()))
    monkeypatch.setattr(
        collector,
        "preflight",
        lambda *_args, **_kwargs: SimpleNamespace(status=collector.STATUS_OK, prompt_tokens=4),
    )
    monkeypatch.setattr(collector, "collect_patch", lambda *_args: "")
    monkeypatch.setattr(collector, "build_row", lambda **_kwargs: {"termination_reason": "max_turns"})
    monkeypatch.setattr(collector, "_public_context_telemetry", lambda *_args, **_kwargs: {})

    class FakeClient:
        def __init__(self):
            self.calls = []
            self.responses = [
                '{"name":"read_file","arguments":{"path":"repo/src/example.py"}}',
                "The inspection is complete.",
            ]

        def create_chat_completion(self, **kwargs):
            self.calls.append(copy.deepcopy(kwargs["messages"]))
            return SimpleNamespace(
                text=self.responses[len(self.calls) - 1],
                usage=SimpleNamespace(prompt_tokens=5, completion_tokens=2),
            )

    clients = []
    task = SimpleNamespace(id="task-a", data={"instruction": "Inspect the example."})
    for arm_checkpoint in ("base_3b@revision", "phase7-one-step-lora"):
        client = FakeClient()
        clients.append(client)
        outcome = collector.run_one_rollout(
            cfg=cfg,
            client=client,
            task=task,
            rollout_id=f"rollout-{len(clients)}",
            rollout_index=0,
            deadline=time.monotonic() + 30,
            tokenizer=object(),
            checkpoint_id=arm_checkpoint,
        )
        assert outcome.row["termination_reason"] == "max_turns"

    assert len({id(session) for session in sessions}) == 2
    for client in clients:
        assert len(client.calls) == 2
        serialized = json.dumps(client.calls)
        assert "SECRET_HIDDEN_VERIFIER_OUTPUT" not in serialized
        assert "VISIBLE_TOOL_OUTPUT" in json.dumps(client.calls[1])
