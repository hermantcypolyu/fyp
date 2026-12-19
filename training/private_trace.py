"""Private token-level rollout evidence for the Phase 7 adapter.

The public v3 trajectory is intentionally a human/analysis record.  It does not
contain the sampled token sequence or behaviour-policy probabilities.  This
module defines the separate owner-only sidecar that is captured at generation
time and converted into the existing :mod:`training.rollout_adapter` contract.

No tokenizer is used here.  A token sequence reconstructed from rendered
messages is not evidence of what the serving policy sampled, so the extractor
accepts only explicit token IDs and probabilities returned by the model service.
"""

from __future__ import annotations

import json
import math
import os
import stat
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from training.rollout_adapter import EpisodeTrainingSample, InvalidRolloutError, TrainableTurn

PRIVATE_TRACE_VERSION = 1
PRIVATE_TRACE_MODE = 0o600


class PrivateTraceError(ValueError):
    """Private training evidence is absent, malformed, or internally inconsistent."""


def _as_mapping(value: Any) -> Any:
    """Convert common SDK response objects without losing fields."""
    if isinstance(value, Mapping):
        return value
    for method_name in ("model_dump", "to_dict", "dict"):
        method = getattr(value, method_name, None)
        if callable(method):
            try:
                converted = method()
            except TypeError:
                converted = method(exclude_none=False)
            if isinstance(converted, Mapping):
                return converted
    return value


def _walk_mappings(value: Any) -> Iterable[Mapping[str, Any]]:
    value = _as_mapping(value)
    if isinstance(value, Mapping):
        yield value
        for child in value.values():
            yield from _walk_mappings(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_mappings(child)


def _sequence(value: Any, *, field: str, integer: bool) -> list[Any]:
    if not isinstance(value, list) or not value:
        raise PrivateTraceError(f"{field} must be a non-empty list returned by the model service")
    output: list[Any] = []
    for item in value:
        if integer:
            if isinstance(item, bool) or not isinstance(item, int):
                raise PrivateTraceError(f"{field} must contain only integer token IDs")
            output.append(item)
        else:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise PrivateTraceError(f"{field} must contain only numeric log probabilities")
            converted = float(item)
            if not math.isfinite(converted):
                raise PrivateTraceError(f"{field} contains a non-finite log probability")
            output.append(converted)
    return output


def _extract_vllm_request_output(response: Any) -> dict[str, Any]:
    """Read sampled-token evidence directly from vLLM 0.6.1 engine outputs."""
    prompt_ids = getattr(response, "prompt_token_ids", None)
    if not isinstance(prompt_ids, (list, tuple)):
        raise PrivateTraceError("vLLM RequestOutput.prompt_token_ids must be a sequence")
    prompt_ids = _sequence(list(prompt_ids), field="prompt_token_ids", integer=True)

    if getattr(response, "finished", None) is not True:
        raise PrivateTraceError("vLLM RequestOutput must be finished before its evidence is captured")
    completions = getattr(response, "outputs", None)
    if not isinstance(completions, (list, tuple)) or len(completions) != 1:
        raise PrivateTraceError("vLLM RequestOutput must contain exactly one CompletionOutput")

    completion = completions[0]
    generation_ids = getattr(completion, "token_ids", None)
    logprobs = getattr(completion, "logprobs", None)
    if not isinstance(generation_ids, (list, tuple)):
        raise PrivateTraceError("vLLM CompletionOutput.token_ids must be a sequence")
    if not isinstance(logprobs, (list, tuple)):
        raise PrivateTraceError("vLLM CompletionOutput.logprobs must be a sequence")

    generation_ids = _sequence(list(generation_ids), field="generation_token_ids", integer=True)
    if len(generation_ids) != len(logprobs):
        raise PrivateTraceError("vLLM sampled token IDs and per-position logprobs must have identical lengths")

    sampled_log_probs: list[float] = []
    for token_id, candidates in zip(generation_ids, logprobs, strict=True):
        if not isinstance(candidates, Mapping) or token_id not in candidates:
            raise PrivateTraceError(f"vLLM logprobs do not contain sampled token ID {token_id}")
        sampled = candidates[token_id]
        sampled = _as_mapping(sampled)
        if isinstance(sampled, Mapping):
            log_prob = sampled.get("logprob")
        else:
            log_prob = getattr(sampled, "logprob", None)
        if isinstance(log_prob, bool) or not isinstance(log_prob, (int, float)):
            raise PrivateTraceError(f"vLLM sampled token ID {token_id} has no numeric log probability")
        log_prob = float(log_prob)
        if not math.isfinite(log_prob):
            raise PrivateTraceError(f"vLLM sampled token ID {token_id} has a non-finite log probability")
        sampled_log_probs.append(log_prob)

    return {
        "prompt_token_ids": prompt_ids,
        "generation_token_ids": generation_ids,
        "generation_log_probs": sampled_log_probs,
        "source_fields": {
            "prompt": "RequestOutput.prompt_token_ids",
            "generation": "CompletionOutput.token_ids",
            "log_probs": "CompletionOutput.logprobs[sampled_token_id].logprob",
        },
    }


def extract_authentic_turn(response: Any) -> dict[str, Any]:
    """Extract exact token evidence from a generation response.

    The supported names cover the NeMo/vLLM training payload and the transparent
    proxy payload described in ADR 0007.  The function deliberately does not
    accept ordinary ``usage.completion_tokens`` or text logprobs without token
    IDs.  Missing metadata is a hard error when training evidence was requested.
    """
    prompt_keys = ("prompt_token_ids",)
    generation_keys = ("generation_token_ids", "completion_token_ids")
    logprob_keys = ("generation_log_probs", "per_token_logps")

    if hasattr(response, "outputs") and hasattr(response, "prompt_token_ids"):
        return _extract_vllm_request_output(response)

    prompt_ids_from_response: list[int] | None = None
    for candidate in _walk_mappings(response):
        if prompt_ids_from_response is None and "prompt_token_ids" in candidate:
            prompt_ids_from_response = _sequence(
                candidate["prompt_token_ids"],
                field="prompt_token_ids",
                integer=True,
            )

    for candidate in _walk_mappings(response):
        prompt_key = next((key for key in prompt_keys if key in candidate), None)
        generation_key = next((key for key in generation_keys if key in candidate), None)
        logprob_key = next((key for key in logprob_keys if key in candidate), None)
        if prompt_key is None or generation_key is None or logprob_key is None:
            continue

        prompt_ids = _sequence(candidate[prompt_key], field="prompt_token_ids", integer=True)
        generation_ids = _sequence(candidate[generation_key], field="generation_token_ids", integer=True)
        log_probs = _sequence(candidate[logprob_key], field="generation_log_probs", integer=False)
        if len(generation_ids) != len(log_probs):
            raise PrivateTraceError("generation_token_ids and generation_log_probs must have identical lengths")
        return {
            "prompt_token_ids": prompt_ids,
            "generation_token_ids": generation_ids,
            "generation_log_probs": log_probs,
            "source_fields": {
                "prompt": prompt_key,
                "generation": generation_key,
                "log_probs": logprob_key,
            },
        }

    # Standard OpenAI/vLLM chat responses expose per-token records under
    # ``choices[].logprobs.content``.  Accept this path only when every token
    # record carries an explicit token ID and log probability.  The usual text
    # plus ``usage.completion_tokens`` response is intentionally rejected.
    for candidate in _walk_mappings(response):
        content = candidate.get("content")
        if not isinstance(content, list) or not content:
            continue
        token_ids: list[int] = []
        log_probs: list[float] = []
        for token in content:
            token = _as_mapping(token)
            if not isinstance(token, Mapping):
                break
            token_id = token.get("token_id", token.get("id"))
            log_prob = token.get("logprob")
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                break
            if isinstance(log_prob, bool) or not isinstance(log_prob, (int, float)):
                break
            converted = float(log_prob)
            if not math.isfinite(converted):
                break
            token_ids.append(token_id)
            log_probs.append(converted)
        else:
            prompt_ids = next((candidate.get(key) for key in prompt_keys if key in candidate), None)
            if prompt_ids is not None or prompt_ids_from_response is not None:
                return {
                    "prompt_token_ids": (
                        _sequence(prompt_ids, field="prompt_token_ids", integer=True)
                        if prompt_ids is not None
                        else prompt_ids_from_response
                    ),
                    "generation_token_ids": token_ids,
                    "generation_log_probs": log_probs,
                    "source_fields": {
                        "prompt": "prompt_token_ids",
                        "generation": "logprobs.content.token_id",
                        "log_probs": "logprobs.content.logprob",
                    },
                }

    raise PrivateTraceError(
        "model response did not return prompt_token_ids, generation_token_ids and "
        "generation_log_probs. Refusing to reconstruct training data from text or token counts."
    )


def make_turn_record(
    response: Any,
    *,
    turn_index: int,
    action_type: str,
    action_name: str | None,
) -> dict[str, Any]:
    """Capture one model-generated turn without storing the visible transcript."""
    if not isinstance(turn_index, int) or turn_index < 0:
        raise PrivateTraceError("turn_index must be a non-negative integer")
    if not isinstance(action_type, str) or not action_type:
        raise PrivateTraceError("action_type must be a non-empty string")
    payload = extract_authentic_turn(response)
    payload.update(
        {
            "turn_index": turn_index,
            "action_type": action_type,
            "action_name": action_name,
        }
    )
    return payload


def make_rollout_record(
    *,
    run_id: str,
    rollout_id: str,
    task_id: str,
    model: str,
    model_revision: str,
    prompt_config_version: str,
    tools_version: str,
    temperature: float,
    top_p: float,
    seed: int,
    turns: list[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build the private sidecar record for one completed model rollout."""
    record = {
        "training_trace_version": PRIVATE_TRACE_VERSION,
        "run_id": run_id,
        "rollout_id": rollout_id,
        "task_id": task_id,
        "model": model,
        "model_revision": model_revision,
        "prompt_config_version": prompt_config_version,
        "tools_version": tools_version,
        "sampling": {"temperature": float(temperature), "top_p": float(top_p), "seed": int(seed)},
        "turns": [dict(turn) for turn in turns],
    }
    validate_private_trace_record(record)
    return record


def validate_private_trace_record(record: Mapping[str, Any]) -> None:
    """Fail closed on identity, seed, and token-level sidecar corruption."""
    required = {
        "training_trace_version",
        "run_id",
        "rollout_id",
        "task_id",
        "model",
        "model_revision",
        "prompt_config_version",
        "tools_version",
        "sampling",
        "turns",
    }
    missing = sorted(required - set(record))
    if missing:
        raise PrivateTraceError(f"private training trace is missing fields: {missing}")
    if record["training_trace_version"] != PRIVATE_TRACE_VERSION:
        raise PrivateTraceError(f"unsupported private training trace version: {record['training_trace_version']!r}")
    for field in ("run_id", "rollout_id", "task_id", "model", "model_revision"):
        if not isinstance(record[field], str) or not record[field]:
            raise PrivateTraceError(f"private training trace {field} must be a non-empty string")
    if not isinstance(record["sampling"], Mapping):
        raise PrivateTraceError("private training trace sampling must be an object")
    sampling = record["sampling"]
    for field in ("temperature", "top_p"):
        if isinstance(sampling.get(field), bool) or not isinstance(sampling.get(field), (int, float)):
            raise PrivateTraceError(f"private training trace sampling.{field} must be numeric")
    if sampling["temperature"] <= 0 or not 0 < sampling["top_p"] <= 1:
        raise PrivateTraceError("private training trace sampling temperature/top_p are out of range")
    if isinstance(sampling.get("seed"), bool) or not isinstance(sampling.get("seed"), int):
        raise PrivateTraceError("private training trace sampling.seed must be an integer")
    turns = record["turns"]
    if not isinstance(turns, list) or not turns:
        raise PrivateTraceError("private training trace turns must be a non-empty list")
    seen: set[int] = set()
    for turn in turns:
        if not isinstance(turn, Mapping):
            raise PrivateTraceError("private training trace turn must be an object")
        index = turn.get("turn_index")
        if isinstance(index, bool) or not isinstance(index, int) or index < 0 or index in seen:
            raise PrivateTraceError("private training trace turn_index values must be unique non-negative integers")
        seen.add(index)
        _sequence(turn.get("prompt_token_ids"), field="prompt_token_ids", integer=True)
        generation = _sequence(turn.get("generation_token_ids"), field="generation_token_ids", integer=True)
        log_probs = _sequence(turn.get("generation_log_probs"), field="generation_log_probs", integer=False)
        if len(generation) != len(log_probs):
            raise PrivateTraceError("generation token IDs and log probabilities have different lengths")
        if not isinstance(turn.get("action_type"), str) or not turn["action_type"]:
            raise PrivateTraceError("private training trace action_type must be a non-empty string")


def write_private_training_jsonl(
    records: Iterable[Mapping[str, Any]],
    path: Path,
    *,
    append: bool = False,
) -> Path:
    """Write owner-only token evidence and verify its mode after the write."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | (os.O_APPEND if append else os.O_TRUNC)
    fd = os.open(path, flags, PRIVATE_TRACE_MODE)
    try:
        os.fchmod(fd, PRIVATE_TRACE_MODE)
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n", closefd=False) as handle:
            for record in records:
                validate_private_trace_record(record)
                handle.write(json.dumps(dict(record), sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        actual = stat.S_IMODE(os.fstat(fd).st_mode)
    finally:
        os.close(fd)
    if actual != PRIVATE_TRACE_MODE:
        raise PrivateTraceError(f"private training trace has mode {actual:04o}, expected 0600")
    return path


def read_private_training_jsonl(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """Read and validate sidecar records, rejecting duplicates and malformed lines."""
    mode = stat.S_IMODE(Path(path).stat().st_mode)
    if mode != PRIVATE_TRACE_MODE:
        raise PrivateTraceError(f"{path}: private training trace mode is {mode:04o}, expected 0600")
    records: dict[tuple[str, str], dict[str, Any]] = {}
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise PrivateTraceError(f"{path}:{line_number}: invalid JSON") from exc
            if not isinstance(record, Mapping):
                raise PrivateTraceError(f"{path}:{line_number}: record is not an object")
            validate_private_trace_record(record)
            key = (record["run_id"], record["rollout_id"])
            if key in records:
                raise PrivateTraceError(f"{path}:{line_number}: duplicate private trace identity {key!r}")
            records[key] = dict(record)
    if not records:
        raise PrivateTraceError(f"{path}: no private training records")
    return records


def adapt_public_and_private(
    public_row: Mapping[str, Any],
    private_record: Mapping[str, Any],
) -> EpisodeTrainingSample:
    """Convert a public v3 row plus its private trace into the existing sample type."""
    try:
        task_id = public_row["task"]["id"]
        reward = public_row["result"]["reward"]
        submitted = public_row["result"]["submitted"]
        run_id = public_row["run_id"]
        rollout_id = public_row["rollout_id"]
    except (KeyError, TypeError) as exc:
        raise InvalidRolloutError("public v3 rollout is missing training identity fields") from exc
    if (private_record.get("run_id"), private_record.get("rollout_id")) != (run_id, rollout_id):
        raise InvalidRolloutError("public row and private training trace identity do not match")
    if private_record.get("task_id") != task_id:
        raise InvalidRolloutError("public row and private training trace task IDs do not match")
    if public_row.get("error") is not None:
        raise InvalidRolloutError("rollouts with public errors are not eligible for training")
    validate_private_trace_record(private_record)
    turns = tuple(
        TrainableTurn(
            output_index=int(turn["turn_index"]),
            action_type=str(turn["action_type"]),
            action_name=turn.get("action_name"),
            prompt_token_ids=tuple(turn["prompt_token_ids"]),
            generation_token_ids=tuple(turn["generation_token_ids"]),
            generation_log_probs=tuple(float(value) for value in turn["generation_log_probs"]),
        )
        for turn in sorted(private_record["turns"], key=lambda item: item["turn_index"])
    )
    if not turns:
        raise InvalidRolloutError("private training trace has no trainable turns")
    return EpisodeTrainingSample(
        task_id=str(task_id),
        reward=float(reward),
        submitted=bool(submitted),
        turns=turns,
        context_item_count=0,
    )
