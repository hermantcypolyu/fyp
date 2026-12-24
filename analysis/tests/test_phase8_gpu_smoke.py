from __future__ import annotations

import json
import os
import sys
from types import SimpleNamespace

import pytest

from scripts import phase8_gpu0_smoke as smoke


class FakeSamplingParams:
    def __init__(self, **kwargs):
        self.values = kwargs


class FakeTorch:
    class cuda:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def empty_cache():
            return None

        @staticmethod
        def synchronize():
            return None

    @staticmethod
    def inference_mode():
        return _InferenceContext()


class _InferenceContext:
    def __enter__(self):
        return None

    def __exit__(self, *_exc):
        return False


class FakeAdapter:
    def __init__(self, arm, prompt_ids):
        self.arm = arm
        self.prompt_ids = prompt_ids
        self._lora_request = object() if arm == "phase7_lora_3b" else None

    def create_chat_completion(self, **kwargs):
        assert kwargs["temperature"] == 0.0
        assert kwargs["top_p"] == 1.0
        assert kwargs["max_tokens"] == 8
        assert kwargs["seed"] == 42
        assert kwargs["prompt_token_ids"] == list(self.prompt_ids)
        token_ids = [101, 102] if self.arm == "base_3b" else [201, 202]
        completion = SimpleNamespace(token_ids=token_ids)
        request = SimpleNamespace(prompt_token_ids=list(self.prompt_ids), outputs=[completion])
        return SimpleNamespace(request_output=request)


@pytest.mark.skipif(os.name != "posix", reason="private evidence requires POSIX descriptor-relative no-follow access")
def test_smoke_harness_uses_two_arm_repeated_generations_without_rollouts(monkeypatch, tmp_path):
    evaluator = smoke.evaluator
    auth = tmp_path / "smoke.json"
    manifest = {
        "base_model": {"local_path": "/model"},
        "adapter": {"sha256": "a" * 64},
    }
    prompt_ids = (10, 11, 12)

    monkeypatch.setitem(sys.modules, "torch", FakeTorch)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(evaluator, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(evaluator, "MANIFEST_PATH", tmp_path / "manifest.json")
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(evaluator, "_authorize_gpu0_inference", lambda *_a, **_k: None)
    clean_calls = []
    monkeypatch.setattr(evaluator, "_git_status_clean", lambda: clean_calls.append(True))
    monkeypatch.setattr(
        evaluator,
        "_check_host_preconditions",
        lambda **_k: (manifest, {"base": tmp_path / "model", "adapter": tmp_path / "adapter"}),
    )
    monkeypatch.setattr(evaluator, "_load_tokenizer_and_config", lambda *_a: (object(), object()))
    monkeypatch.setattr(
        evaluator,
        "_load_engine",
        lambda *_a, **_k: (object(), FakeSamplingParams, object()),
    )
    monkeypatch.setattr(smoke, "render_chat_prompt", lambda *_a: ("synthetic", prompt_ids))
    monkeypatch.setattr(
        evaluator, "_make_adapter", lambda _engine, _sampling, arm, _lora, _torch: FakeAdapter(arm, prompt_ids)
    )

    def forbidden(*_a, **_k):
        pytest.fail("smoke harness entered a task rollout or official evaluation writer")

    monkeypatch.setattr(evaluator, "run_evaluation", forbidden)
    monkeypatch.setattr(evaluator, "_write_attempt", forbidden)
    monkeypatch.setattr(evaluator, "_write_pair", forbidden)

    result = smoke.run_smoke(auth)

    assert clean_calls == [True]
    assert result["status"] == "PASS"
    assert result["purpose"] == evaluator.GPU_SMOKE_AUTHORIZATION_PURPOSE
    assert result["training_executed"] is False
    assert result["evaluation_rollout_executed"] is False
    assert result["heldout_accessed"] is False
    assert set(result["arms"]) == {"base_3b", "phase7_lora_3b"}
    assert all(arm["repeat_equal"] for arm in result["arms"].values())
    assert result["arms"]["base_3b"]["routing"] == "base"
    assert result["arms"]["phase7_lora_3b"]["routing"] == "lora"


def test_smoke_cli_requires_authorization_argument(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["phase8_gpu0_smoke.py"],
    )
    with pytest.raises(SystemExit):
        smoke.main([])
