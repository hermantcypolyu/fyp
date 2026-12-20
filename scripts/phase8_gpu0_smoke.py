#!/usr/bin/env python
"""Standalone authorized GPU 0 compatibility smoke for Phase 8 v3."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.context_budget import prompt_hash, render_chat_prompt  # noqa: E402
from scripts import evaluate_phase8 as evaluator  # noqa: E402


class Phase8SmokeError(RuntimeError):
    pass


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--authorization-file",
        type=Path,
        required=True,
        help="root-issued smoke-only GPU authorization artifact",
    )
    return parser.parse_args(argv)


def run_smoke(
    authorization_file: Path,
) -> dict[str, Any]:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    manifest = json.loads(evaluator.MANIFEST_PATH.read_text(encoding="utf-8"))
    evaluator._authorize_gpu0_inference(
        authorization_file,
        manifest,
        required_purpose=evaluator.GPU_SMOKE_AUTHORIZATION_PURPOSE,
    )
    evaluator._git_status_clean()

    manifest, paths = evaluator._check_host_preconditions(
        authorization_file=authorization_file,
        required_purpose=evaluator.GPU_SMOKE_AUTHORIZATION_PURPOSE,
    )

    import torch

    tokenizer, _cfg = evaluator._load_tokenizer_and_config(manifest, evaluator.RUN_ID)
    engine, sampling_type, lora_request = evaluator._load_engine(
        manifest,
        paths,
        authorization_file=authorization_file,
        required_purpose=evaluator.GPU_SMOKE_AUTHORIZATION_PURPOSE,
    )
    messages = [{"role": "user", "content": "Reply with exactly OK."}]
    _rendered, prompt_ids = render_chat_prompt(messages, tokenizer)
    if not prompt_ids:
        raise Phase8SmokeError("synthetic prompt rendered to no token IDs")
    prompt_sha = prompt_hash(prompt_ids)

    arms: dict[str, dict[str, Any]] = {}
    try:
        for arm in ("base_3b", "phase7_lora_3b"):
            adapter = evaluator._make_adapter(
                engine,
                sampling_type,
                arm,
                lora_request,
                torch,
            )
            generations: list[list[int]] = []
            for _repeat in range(2):
                response = adapter.create_chat_completion(
                    model=evaluator.BASE_MODEL_NAME,
                    messages=messages,
                    temperature=0.0,
                    top_p=1.0,
                    max_tokens=8,
                    seed=42,
                    prompt_token_ids=list(prompt_ids),
                    timeout=600,
                )
                request_output = response.request_output
                returned_prompt_ids = getattr(request_output, "prompt_token_ids", None)
                if list(returned_prompt_ids or []) != list(prompt_ids):
                    raise Phase8SmokeError(f"{arm}: submitted and returned prompt token IDs differ")
                completion_outputs = getattr(request_output, "outputs", None)
                if not isinstance(completion_outputs, (list, tuple)) or len(completion_outputs) != 1:
                    raise Phase8SmokeError(f"{arm}: vLLM did not return exactly one completion")
                token_ids = getattr(completion_outputs[0], "token_ids", None)
                if not isinstance(token_ids, (list, tuple)) or not token_ids:
                    raise Phase8SmokeError(f"{arm}: vLLM returned no generated token IDs")
                generations.append(list(token_ids))

            if generations[0] != generations[1]:
                raise Phase8SmokeError(f"{arm}: repeated greedy generations produced different token IDs")
            arms[arm] = {
                "repeat_equal": True,
                "generated_token_count": len(generations[0]),
                "generated_token_ids_sha256": hashlib.sha256(
                    json.dumps(generations[0], separators=(",", ":")).encode("utf-8")
                ).hexdigest(),
                "routing": "base" if arm == "base_3b" else "lora",
            }
    finally:
        del engine
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

    return {
        "status": "PASS",
        "purpose": evaluator.GPU_SMOKE_AUTHORIZATION_PURPOSE,
        "gpu_index": 0,
        "model": evaluator.BASE_MODEL_NAME,
        "revision": evaluator.BASE_MODEL_REVISION,
        "checkpoint_id": evaluator.CHECKPOINT_ID_LORA,
        "prompt_token_count": len(prompt_ids),
        "prompt_token_ids_sha256": prompt_sha,
        "arms": arms,
        "training_executed": False,
        "evaluation_rollout_executed": False,
        "heldout_accessed": False,
    }


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if not args.authorization_file.is_absolute():
        raise Phase8SmokeError("smoke authorization must be an absolute path")
    result = run_smoke(
        args.authorization_file,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
