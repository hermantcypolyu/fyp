from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from scripts.collect_baseline_rollouts import _assistant_tool_call_message, parse_tool_calls
from training.private_trace import PrivateTraceError, make_turn_record
from training.vllm_adapter import NativeVLLMAdapter, VLLMAdapterError, verify_local_model_revision


class FakeSamplingParams:
    def __init__(self, **kwargs):
        self.values = kwargs


class FakeEngine:
    def __init__(self, output):
        self.output = output
        self.calls = []

    def chat(self, messages, *, sampling_params, use_tqdm):
        self.calls.append((messages, sampling_params, use_tqdm))
        return [self.output]


class GenerateEngine:
    def __init__(self, output):
        self.output = output
        self.calls = []

    def chat(self, *_args, **_kwargs):
        pytest.fail("pre-rendered prompts must use the exact-token-ID generation path")

    def generate(self, inputs, *, sampling_params, use_tqdm, lora_request=None):
        self.calls.append((inputs, sampling_params, use_tqdm, lora_request))
        return [self.output]


class DelayedEngine(FakeEngine):
    def chat(self, messages, *, sampling_params, use_tqdm):
        time.sleep(0.01)
        return super().chat(messages, sampling_params=sampling_params, use_tqdm=use_tqdm)


class FailingEngine(FakeEngine):
    def chat(self, messages, *, sampling_params, use_tqdm):
        raise RuntimeError("engine unavailable")


class ChatTemplateMutatingEngine(FakeEngine):
    """Model vLLM 0.6.1.post2 converting nested tool arguments in place."""

    def __init__(self, outputs):
        self.outputs = outputs
        self.calls = []

    def chat(self, messages, *, sampling_params, use_tqdm):
        for message in messages:
            for tool_call in message.get("tool_calls", []):
                arguments = tool_call["function"]["arguments"]
                tool_call["function"]["arguments"] = json.loads(arguments)
        self.calls.append((messages, sampling_params, use_tqdm))
        return [self.outputs[len(self.calls) - 1]]


def make_engine_output(
    *,
    text='{"name":"read_file","arguments":{}}',
    prompt_token_ids=None,
    token_ids=None,
    logprobs=None,
    finished=True,
):
    if prompt_token_ids is None:
        prompt_token_ids = [10, 11]
    if token_ids is None:
        token_ids = [20, 21]
    if logprobs is None:
        logprobs = [
            {20: SimpleNamespace(logprob=-0.2), 99: SimpleNamespace(logprob=-0.01)},
            {21: SimpleNamespace(logprob=-0.3), 98: SimpleNamespace(logprob=-0.02)},
        ]
    completion = SimpleNamespace(text=text, token_ids=token_ids, logprobs=logprobs)
    return SimpleNamespace(
        prompt_token_ids=prompt_token_ids,
        outputs=[completion],
        finished=finished,
    )


def test_native_adapter_preserves_sampling_and_extracts_sampled_token_logprobs():
    output = make_engine_output()
    engine = FakeEngine(output)
    adapter = NativeVLLMAdapter(engine, FakeSamplingParams, model_name="pinned-model")
    messages = [
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1"}]},
        {"role": "tool", "content": "result", "tool_call_id": "call_1"},
    ]

    response = adapter.create_chat_completion(
        model="pinned-model",
        messages=messages,
        temperature=0.7,
        top_p=0.9,
        max_tokens=128,
        seed=314,
        logprobs=True,
        timeout=30,
    )
    trace_turn = make_turn_record(
        response.request_output,
        turn_index=1,
        action_type="tool_call",
        action_name="read_file",
    )

    assert response.text == output.outputs[0].text
    assert engine.calls[0][0] == messages
    assert engine.calls[0][0] is not messages
    assert engine.calls[0][2] is False
    assert engine.calls[0][1].values == {
        "temperature": 0.7,
        "top_p": 0.9,
        "max_tokens": 128,
        "seed": 314,
        "logprobs": 1,
    }
    assert trace_turn["generation_token_ids"] == [20, 21]
    assert trace_turn["generation_log_probs"] == [-0.2, -0.3]
    assert trace_turn["prompt_token_ids"] == [10, 11]


def test_native_adapter_passes_exact_preflight_token_ids_to_generate():
    token_ids = [10, 11, 12, 13]
    engine = GenerateEngine(make_engine_output(prompt_token_ids=token_ids))
    lora_request = object()
    adapter = NativeVLLMAdapter(
        engine,
        FakeSamplingParams,
        model_name="pinned-model",
        lora_request=lora_request,
    )

    response = adapter.create_chat_completion(
        model="pinned-model",
        messages=[{"role": "user", "content": "not rerendered"}],
        temperature=1.0,
        top_p=1.0,
        max_tokens=64,
        seed=42,
        prompt_token_ids=token_ids,
    )

    assert engine.calls[0][0] == {"prompt_token_ids": token_ids}
    assert engine.calls[0][2] is False
    assert engine.calls[0][3] is lora_request
    assert response.request_output.prompt_token_ids == token_ids


def test_native_adapter_rejects_vllm_prompt_id_mismatch():
    engine = GenerateEngine(make_engine_output(prompt_token_ids=[10, 11]))
    adapter = NativeVLLMAdapter(engine, FakeSamplingParams, model_name="pinned-model")

    with pytest.raises(VLLMAdapterError, match="differ from the preflight-rendered input"):
        adapter.create_chat_completion(
            model="pinned-model",
            messages=[{"role": "user", "content": "prompt"}],
            temperature=1.0,
            top_p=1.0,
            max_tokens=64,
            seed=42,
            prompt_token_ids=[10, 11, 12],
        )


def test_native_chat_template_mutation_preserves_read_edit_next_turn_history():
    outputs = [
        make_engine_output(text='{"name":"read_file","arguments":{"path":"repo/src/pagination.py"}}'),
        make_engine_output(
            text=(
                '{"name":"edit_file","arguments":{"path":"repo/src/pagination.py",'
                '"old_str":"total_pages(count, per_page)",'
                '"new_str":"total_pages(count, per_page + 1)"}}'
            )
        ),
        make_engine_output(text="The edit is complete."),
    ]
    engine = ChatTemplateMutatingEngine(outputs)
    adapter = NativeVLLMAdapter(engine, FakeSamplingParams, model_name="pinned-model")
    messages = [{"role": "user", "content": "Fix pagination."}]

    for turn_index in range(1, 4):
        response = adapter.create_chat_completion(
            model="pinned-model",
            messages=messages,
            temperature=0.7,
            top_p=0.9,
            max_tokens=128,
            seed=314,
        )
        calls = parse_tool_calls(SimpleNamespace(content=response.text))
        if calls:
            assistant_message, call_ids = _assistant_tool_call_message(calls, turn_index=turn_index)
            assistant_message["content"] = response.text
            messages.append(assistant_message)
            for call_id in call_ids:
                messages.append({"role": "tool", "content": "tool result", "tool_call_id": call_id})

    assert len(engine.calls) == 3
    original_tool_calls = [call for message in messages for call in message.get("tool_calls", [])]
    assert [call["function"]["name"] for call in original_tool_calls] == ["read_file", "edit_file"]
    assert all(isinstance(call["function"]["arguments"], str) for call in original_tool_calls)
    assert all(
        isinstance(call["function"]["arguments"], dict)
        for message in engine.calls[2][0]
        for call in message.get("tool_calls", [])
    )
    assert json.loads(original_tool_calls[0]["function"]["arguments"]) == {"path": "repo/src/pagination.py"}
    assert json.loads(original_tool_calls[1]["function"]["arguments"]) == {
        "path": "repo/src/pagination.py",
        "old_str": "total_pages(count, per_page)",
        "new_str": "total_pages(count, per_page + 1)",
    }


@pytest.mark.parametrize(
    ("output", "message"),
    [
        (
            make_engine_output(logprobs=[{99: SimpleNamespace(logprob=-0.1)}, {21: SimpleNamespace(logprob=-0.3)}]),
            "do not contain sampled token ID 20",
        ),
        (make_engine_output(logprobs=[{20: SimpleNamespace(logprob=-0.2)}]), "identical lengths"),
        (make_engine_output(finished=False), "must be finished"),
        (make_engine_output(prompt_token_ids=[10, True]), "integer token IDs"),
    ],
)
def test_native_adapter_rejects_missing_or_inconsistent_token_evidence(output, message):
    adapter = NativeVLLMAdapter(FakeEngine(output), FakeSamplingParams, model_name="pinned-model")
    response = adapter.create_chat_completion(
        model="pinned-model",
        messages=[{"role": "user", "content": "prompt"}],
        temperature=1.0,
        top_p=1.0,
        max_tokens=32,
        seed=12,
        logprobs=True,
        timeout=30,
    )

    with pytest.raises(PrivateTraceError, match=message):
        make_turn_record(
            response.request_output,
            turn_index=0,
            action_type="no_tool",
            action_name=None,
        )


def test_native_adapter_rejects_a_different_model_identity():
    adapter = NativeVLLMAdapter(FakeEngine(make_engine_output()), FakeSamplingParams, model_name="pinned-model")

    with pytest.raises(VLLMAdapterError, match="does not match pinned model"):
        adapter.create_chat_completion(
            model="another-model",
            messages=[],
            temperature=1.0,
            top_p=1.0,
            max_tokens=32,
            seed=12,
        )


def test_native_adapter_discards_generation_that_returns_after_timeout():
    adapter = NativeVLLMAdapter(DelayedEngine(make_engine_output()), FakeSamplingParams, model_name="pinned-model")

    with pytest.raises(VLLMAdapterError, match="exceeded"):
        adapter.create_chat_completion(
            model="pinned-model",
            messages=[],
            temperature=1.0,
            top_p=1.0,
            max_tokens=32,
            seed=12,
            timeout=0.001,
        )


def test_native_adapter_surfaces_engine_errors():
    adapter = NativeVLLMAdapter(FailingEngine(None), FakeSamplingParams, model_name="pinned-model")

    with pytest.raises(VLLMAdapterError, match="engine unavailable"):
        adapter.create_chat_completion(
            model="pinned-model",
            messages=[],
            temperature=1.0,
            top_p=1.0,
            max_tokens=32,
            seed=12,
        )


def test_local_model_revision_metadata_must_match_every_model_file(tmp_path):
    model_path = tmp_path / "model"
    metadata_dir = model_path / ".cache" / "huggingface" / "download"
    metadata_dir.mkdir(parents=True)
    for name in ("config.json", "model.safetensors"):
        (model_path / name).write_text("model-file", encoding="utf-8")
        (metadata_dir / f"{name}.metadata").write_text("pinned-revision\netag\n0\n", encoding="utf-8")

    verify_local_model_revision(model_path, "pinned-revision")

    (metadata_dir / "model.safetensors.metadata").write_text("different-revision\netag\n0\n", encoding="utf-8")
    with pytest.raises(VLLMAdapterError, match="expected 'pinned-revision'"):
        verify_local_model_revision(model_path, "pinned-revision")


def test_local_model_revision_metadata_is_required(tmp_path):
    model_path = tmp_path / "model"
    metadata_dir = model_path / ".cache" / "huggingface" / "download"
    metadata_dir.mkdir(parents=True)
    (model_path / "config.json").write_text("{}", encoding="utf-8")

    with pytest.raises(VLLMAdapterError, match="missing Hugging Face revision metadata"):
        verify_local_model_revision(model_path, "pinned-revision")
