"""Small serving adapter for native vLLM 0.6.1 RequestOutput objects."""

from __future__ import annotations

import math
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any


class VLLMAdapterError(RuntimeError):
    """The native vLLM engine could not satisfy the serving adapter contract."""

    def __init__(self, message: str, *, model_executed: bool = False) -> None:
        super().__init__(message)
        self.model_executed = model_executed


def verify_local_model_revision(model_path: Path, revision: str) -> None:
    """Require Hugging Face download metadata to identify every local file's revision."""
    metadata_dir = model_path / ".cache" / "huggingface" / "download"
    if not model_path.is_dir() or not metadata_dir.is_dir():
        raise VLLMAdapterError(f"{model_path} is not a revision-tracked Hugging Face download")

    model_files = [path for path in model_path.iterdir() if path.is_file()]
    if not model_files:
        raise VLLMAdapterError(f"{model_path} contains no model files")
    for model_file in model_files:
        metadata_path = metadata_dir / f"{model_file.name}.metadata"
        try:
            recorded_revision = metadata_path.read_text(encoding="utf-8").splitlines()[0]
        except (OSError, IndexError) as exc:
            raise VLLMAdapterError(f"missing Hugging Face revision metadata for {model_file.name}") from exc
        if recorded_revision != revision:
            raise VLLMAdapterError(
                f"{model_file.name} is recorded at revision {recorded_revision!r}, expected {revision!r}"
            )


@dataclass(frozen=True)
class NativeVLLMResponse:
    """The text and unmodified engine output for one chat completion."""

    text: str
    request_output: Any
    usage: Any | None


class NativeVLLMAdapter:
    """Expose native vLLM chat generation to the rollout collector."""

    def __init__(
        self,
        engine: Any,
        sampling_params_type: Any,
        *,
        model_name: str,
        lora_request: Any | None = None,
    ) -> None:
        self._engine = engine
        self._sampling_params_type = sampling_params_type
        self._model_name = model_name
        self._lora_request = lora_request

    def create_chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float,
        top_p: float,
        max_tokens: int,
        seed: int,
        logprobs: bool = False,
        timeout: float | None = None,
        prompt_token_ids: list[int] | tuple[int, ...] | None = None,
    ) -> NativeVLLMResponse:
        if model != self._model_name:
            raise VLLMAdapterError(f"request model {model!r} does not match pinned model {self._model_name!r}")
        if timeout is not None and (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise VLLMAdapterError("request timeout must be a positive number")

        sampling_params = self._sampling_params_type(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            seed=seed,
            logprobs=1 if logprobs else None,
        )
        started = time.monotonic()
        try:
            chat_kwargs = {"sampling_params": sampling_params, "use_tqdm": False}
            if self._lora_request is not None:
                chat_kwargs["lora_request"] = self._lora_request
            if prompt_token_ids is None:
                outputs = self._engine.chat(deepcopy(messages), **chat_kwargs)
            else:
                if not prompt_token_ids or any(
                    isinstance(token_id, bool) or not isinstance(token_id, int) for token_id in prompt_token_ids
                ):
                    raise VLLMAdapterError("pre-rendered prompt token IDs are malformed")
                outputs = self._engine.generate(
                    {"prompt_token_ids": list(prompt_token_ids)},
                    **chat_kwargs,
                )
        except Exception as exc:
            if isinstance(exc, VLLMAdapterError):
                raise
            raise VLLMAdapterError(f"native vLLM generation failed: {exc}", model_executed=True) from exc
        if timeout is not None and time.monotonic() - started > timeout:
            raise VLLMAdapterError(
                f"native vLLM generation exceeded the {timeout:.3f}s request timeout",
                model_executed=True,
            )
        if not isinstance(outputs, (list, tuple)) or len(outputs) != 1:
            raise VLLMAdapterError("native vLLM chat must return exactly one RequestOutput", model_executed=True)

        request_output = outputs[0]
        completions = getattr(request_output, "outputs", None)
        if not isinstance(completions, (list, tuple)) or len(completions) != 1:
            raise VLLMAdapterError(
                "native vLLM RequestOutput must contain exactly one CompletionOutput",
                model_executed=True,
            )
        text = getattr(completions[0], "text", None)
        if not isinstance(text, str):
            raise VLLMAdapterError("native vLLM CompletionOutput.text must be a string", model_executed=True)

        prompt_ids = getattr(request_output, "prompt_token_ids", None)
        if prompt_token_ids is not None and list(prompt_ids or []) != list(prompt_token_ids):
            raise VLLMAdapterError(
                "vLLM returned prompt token IDs that differ from the preflight-rendered input",
                model_executed=True,
            )
        generation_ids = getattr(completions[0], "token_ids", None)
        usage = None
        if isinstance(prompt_ids, (list, tuple)) and isinstance(generation_ids, (list, tuple)):
            usage = SimpleNamespace(
                prompt_tokens=len(prompt_ids),
                completion_tokens=len(generation_ids),
                total_tokens=len(prompt_ids) + len(generation_ids),
            )
        return NativeVLLMResponse(text=text, request_output=request_output, usage=usage)
