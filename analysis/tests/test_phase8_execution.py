from __future__ import annotations

import copy
import hashlib
import json
import os
import stat
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from analysis import trace as trace_module
from analysis.trace import Timer, build_row, write_jsonl
from scripts import collect_baseline_rollouts as collector
from scripts import evaluate_phase8 as evaluator
from scripts import phase8_cpu_preflight as cpu_preflight

REPO_ROOT = Path(__file__).resolve().parents[2]
EVALUATION_INPUTS_SHA256 = "f" * 64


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


def _trace_row(task_id: str, arm: str, index: int, seed: int, run_id: str = evaluator.RUN_ID) -> dict:
    task = SimpleNamespace(
        id=task_id,
        split="train",
        category="bug_fix",
        difficulty="easy",
        n_tests=1,
        data={"constraints": {}, "provenance": {}},
    )
    result = SimpleNamespace(
        reward=-1.0,
        pass_fraction=0.0,
        passed=0,
        collected=1,
        floor_tests=0,
        gates=[],
        submitted=False,
    )
    return build_row(
        run_id=run_id,
        rollout_id=f"{run_id}__{task_id}__r{index:02d}",
        task=task,
        result=result,
        tool_calls=[],
        timer=Timer.start(),
        model=evaluator.BASE_MODEL_NAME,
        checkpoint_id=evaluator.CHECKPOINT_ID_BASE if arm == "base_3b" else evaluator.CHECKPOINT_ID_LORA,
        random_seed=seed,
        base_seed=42,
        sampling_seed=seed,
        sampling_seed_derivation="sha256_u32_v1",
        rollout_index=index,
        seed_policy="per_rollout",
        prompt_config_version="baseline_phase6_v1",
        transport="direct",
        token_usage={"prompt": 1, "completion": 1, "total": 2},
        turns_used=0,
    )


def _prepare_resume_artifacts(tmp_path, monkeypatch, *, pair_status="complete"):
    run_id = evaluator.RUN_ID
    monkeypatch.setattr(evaluator, "REPO_ROOT", tmp_path / "repo")
    context_policy_path = evaluator.REPO_ROOT / evaluator.PHASE8_CONTEXT_POLICY_RELATIVE
    context_policy_path.parent.mkdir(parents=True)
    context_policy_path.write_text('{"version":"phase8_structured_context_v1"}\n', encoding="utf-8")
    context_policy_sha = hashlib.sha256(context_policy_path.read_bytes()).hexdigest()
    run_dir = evaluator.output_root_for_run_id(run_id)
    pair_dir = run_dir / "pairs"
    attempt_dir = run_dir / "attempts" / "task-a__r00"
    pair_dir.mkdir(parents=True)
    attempt_dir.mkdir(parents=True)
    manifest_path = tmp_path / "validation_manifest.json"
    manifest_path.write_text('{"frozen": true}\n', encoding="utf-8")
    manifest_sha = evaluator.sha256_file(manifest_path)
    checkpoint_sha = "c" * 64
    provenance = {
        "git_commit": "a" * 40,
        "source_sha256": {"scripts/evaluate_phase8.py": "b" * 64},
    }
    monkeypatch.setattr(evaluator, "MANIFEST_PATH", manifest_path)
    monkeypatch.setattr(evaluator, "_execution_provenance", lambda: provenance)
    monkeypatch.setattr(evaluator, "verify_manifest", lambda _manifest: None)
    monkeypatch.setattr(
        evaluator,
        "verify_phase7_artifacts",
        lambda _root: {"checkpoint_sha256": checkpoint_sha},
    )
    base_row = _trace_row("task-a", "base_3b", 0, 123, run_id)
    lora_row = _trace_row("task-a", "phase7_lora_3b", 0, 123, run_id)
    arms = {"base_3b": base_row, "phase7_lora_3b": lora_row}
    pair = {
        "run_id": run_id,
        "task_id": "task-a",
        "rollout_index": 0,
        "sampling_seed": 123,
        "validation_manifest_sha256": manifest_sha,
        "context_policy_version": evaluator.PHASE8_CONTEXT_POLICY_VERSION,
        "context_policy_sha256": context_policy_sha,
        "status": pair_status,
        **arms,
    }
    (pair_dir / "task-a__r00.json").write_text(json.dumps(pair), encoding="utf-8")
    for arm, row in arms.items():
        private_relative = Path("private_context") / "task-a__r00" / f"{arm}.json"
        token_ids = [2]
        token_ids_sha = evaluator.prompt_hash(token_ids)
        private_evidence = {
            "tool_evidence": [],
            "prompt_observations": [
                {
                    "turn_index": 0,
                    "phase": "generation_input",
                    "canonical_prompt_token_ids": token_ids,
                    "prompt_token_ids_sha256": token_ids_sha,
                    "runtime_rendered_prompt_sha256": "f" * 64,
                    "prompt_tokens": len(token_ids),
                    "prompt_sha256": token_ids_sha,
                    "returned_prompt_token_ids_sha256": token_ids_sha,
                }
            ],
        }
        private_record = {
            "run_id": run_id,
            "attempt_id": evaluator._attempt_id(run_id, "task-a", 0),
            "validation_manifest_sha256": manifest_sha,
            "context_policy_version": evaluator.PHASE8_CONTEXT_POLICY_VERSION,
            "context_policy_sha256": context_policy_sha,
            "task_id": "task-a",
            "rollout_index": 0,
            "sampling_seed": 123,
            "arm": arm,
            "evidence": private_evidence,
        }
        private_path = run_dir / private_relative
        evaluator.secure_write_private_log_immutable(private_path, private_record, root=run_dir)
        record = {
            "run_id": run_id,
            "attempt_id": evaluator._attempt_id(run_id, "task-a", 0),
            "task_id": "task-a",
            "rollout_index": 0,
            "sampling_seed": 123,
            "arm": arm,
            "status": "complete",
            "validation_manifest_sha256": manifest_sha,
            "context_policy_version": evaluator.PHASE8_CONTEXT_POLICY_VERSION,
            "context_policy_sha256": context_policy_sha,
            "private_context_path": private_relative.as_posix(),
            "private_context_sha256": evaluator.sha256_file(private_path),
            "prompt_observations": evaluator._public_prompt_observations(private_evidence),
            "trace_row": row,
        }
        (attempt_dir / f"{arm}.json").write_text(json.dumps(record), encoding="utf-8")
        trace_path = run_dir / arm / "rollouts.jsonl"
        write_jsonl([row], trace_path)
    identity, identity_sha = evaluator._build_run_identity(
        run_id,
        manifest_sha,
        EVALUATION_INPUTS_SHA256,
        checkpoint_sha,
        provenance,
        context_policy_sha,
    )
    metadata = {
        "run_id": run_id,
        "run_identity": identity,
        "run_identity_sha256": identity_sha,
        "validation_manifest_sha256": manifest_sha,
        "evaluation_inputs_sha256": EVALUATION_INPUTS_SHA256,
        "base_model": evaluator.BASE_MODEL_NAME,
        "base_revision": evaluator.BASE_MODEL_REVISION,
        "adapter_checkpoint_id": evaluator.CHECKPOINT_ID_LORA,
        "adapter_sha256": checkpoint_sha,
        "context_policy_version": evaluator.PHASE8_CONTEXT_POLICY_VERSION,
        "context_policy_sha256": context_policy_sha,
        "arms": ["base_3b", "phase7_lora_3b"],
        "inference_only": True,
        "evaluator_git_commit": provenance["git_commit"],
        "execution_source_sha256": provenance["source_sha256"],
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(metadata), encoding="utf-8")
    return run_id, run_dir, manifest_sha, checkpoint_sha, provenance, arms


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


def test_run_id_validation_and_output_path_are_strict():
    assert evaluator.validate_run_id(evaluator.RUN_ID) == evaluator.RUN_ID
    assert evaluator.output_root_for_run_id(evaluator.RUN_ID) == (
        evaluator.REPO_ROOT / f"results/raw/{evaluator.RUN_ID}"
    )
    for bad_run_id in ("", "../escape", "Uppercase", "run-id", "a/b", "phase8_train_validation_3b_paired_v2"):
        with pytest.raises(evaluator.Phase8ExecutionError, match="run ID"):
            evaluator.validate_run_id(bad_run_id)


def test_run_id_cli_defaults_to_retry1_and_rejects_previous_run(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["evaluate_phase8.py"])
    assert evaluator.parse_args().run_id == "phase8_train_validation_3b_paired_v3_retry1"

    monkeypatch.setattr(sys, "argv", ["evaluate_phase8.py", "--run-id", "phase8_train_validation_3b_paired_v2"])
    with pytest.raises(SystemExit):
        evaluator.parse_args()
    with pytest.raises(evaluator.Phase8ExecutionError, match="fresh run ID"):
        evaluator.validate_run_id("phase8_train_validation_3b_paired_v3")


def test_run_identity_digest_binds_each_provenance_component():
    provenance = {
        "git_commit": "a" * 40,
        "source_sha256": {"scripts/evaluate_phase8.py": "b" * 64},
    }
    identity, digest = evaluator._build_run_identity(
        evaluator.RUN_ID,
        "c" * 64,
        EVALUATION_INPUTS_SHA256,
        "d" * 64,
        provenance,
        "e" * 64,
    )
    assert identity == {
        "run_id": evaluator.RUN_ID,
        "evaluator_git_commit": "a" * 40,
        "evaluator_source_sha256": "b" * 64,
        "validation_manifest_sha256": "c" * 64,
        "evaluation_inputs_sha256": EVALUATION_INPUTS_SHA256,
        "base_model_revision": evaluator.BASE_MODEL_REVISION,
        "lora_checkpoint_sha256": "d" * 64,
        "authorization_purpose": evaluator.GPU_INFERENCE_AUTHORIZATION_PURPOSE,
        "gpu_index": 0,
        "context_policy_version": evaluator.PHASE8_CONTEXT_POLICY_VERSION,
        "context_policy_sha256": "e" * 64,
    }

    variants = [
        ("e" * 64, "c" * 64, "f" * 64, provenance),
        ("c" * 64, "e" * 64, "d" * 64, provenance),
        ("f" * 64, "c" * 64, "d" * 64, provenance),
        (
            "c" * 64,
            "c" * 64,
            "d" * 64,
            {"git_commit": "e" * 40, "source_sha256": provenance["source_sha256"]},
        ),
        (
            "c" * 64,
            "c" * 64,
            "d" * 64,
            {"git_commit": provenance["git_commit"], "source_sha256": {"scripts/evaluate_phase8.py": "f" * 64}},
        ),
    ]
    assert all(
        evaluator._build_run_identity(
            evaluator.RUN_ID,
            manifest_sha,
            EVALUATION_INPUTS_SHA256,
            checkpoint_sha,
            changed_provenance,
            policy_sha,
        )[1]
        != digest
        for policy_sha, manifest_sha, checkpoint_sha, changed_provenance in variants
    )


def test_manifest_provenance_is_non_circular_and_source_verifiable(monkeypatch):
    base_commit = "d" * 40
    monkeypatch.setattr(cpu_preflight, "_git_output", lambda *_args: base_commit)
    monkeypatch.setattr(
        cpu_preflight,
        "sha256_file",
        lambda path: hashlib.sha256(Path(path).as_posix().encode("utf-8")).hexdigest(),
    )
    provenance = cpu_preflight._implementation_provenance()

    assert provenance["scheme"] == "phase8_source_files_sha256_v2"
    assert provenance["implementation_base_commit"] == base_commit
    assert set(provenance["implementation_sources_sha256"]) == set(cpu_preflight.PROVENANCE_SOURCE_PATHS)
    assert "configs/eval/phase8_validation_manifest.json" not in provenance["implementation_sources_sha256"]
    cpu_preflight._verify_implementation_provenance(provenance)

    changed = copy.deepcopy(provenance)
    changed["implementation_sources_sha256"]["scripts/evaluate_phase8.py"] = "0" * 64
    with pytest.raises(cpu_preflight.Phase8ProtocolError, match="source SHA-256"):
        cpu_preflight._verify_implementation_provenance(changed)


def test_preflight_execution_policy_is_unambiguous_and_cpu_only(monkeypatch):
    assert cpu_preflight._verify_execution_policy_config() == {
        "cpu_preflight_no_model_load": True,
        "gpu_inference_policy": "gpu0_only_after_explicit_authorization",
        "gpu_training_allowed": False,
        "no_seven_b": True,
        "heldout_path_denial": True,
        "fresh_sandbox_per_rollout": True,
    }
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    cpu_preflight._require_cpu_only()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(cpu_preflight.Phase8ProtocolError, match="CPU-only"):
        cpu_preflight._require_cpu_only()


def test_new_run_refuses_existing_directory_and_resume_refuses_missing_directory(monkeypatch, tmp_path):
    monkeypatch.setattr(evaluator, "REPO_ROOT", tmp_path)
    run_id = evaluator.RUN_ID
    run_dir = evaluator.output_root_for_run_id(run_id)
    run_dir.mkdir(parents=True)

    with pytest.raises(evaluator.Phase8ExecutionError, match="fresh output directory"):
        evaluator._load_complete_pairs(
            run_dir,
            run_id,
            "a" * 64,
            evaluation_inputs_sha256=EVALUATION_INPUTS_SHA256,
            resume=False,
        )
    with pytest.raises(evaluator.Phase8ExecutionError, match="without its existing output directory"):
        monkeypatch.setattr(evaluator, "REPO_ROOT", tmp_path / "missing")
        evaluator._load_complete_pairs(
            evaluator.output_root_for_run_id(run_id),
            run_id,
            "a" * 64,
            evaluation_inputs_sha256=EVALUATION_INPUTS_SHA256,
            resume=True,
        )


@pytest.mark.skipif(os.name != "posix", reason="private evidence requires POSIX descriptor-relative no-follow access")
def test_fresh_run_writes_identity_only_under_selected_run_id(monkeypatch, tmp_path):
    monkeypatch.setattr(evaluator, "REPO_ROOT", tmp_path)
    policy_path = evaluator.REPO_ROOT / evaluator.PHASE8_CONTEXT_POLICY_RELATIVE
    policy_path.parent.mkdir(parents=True)
    policy_path.write_text('{"version":"phase8_structured_context_v1"}\n', encoding="utf-8")
    context_policy_sha = hashlib.sha256(policy_path.read_bytes()).hexdigest()
    checkpoint_sha = "d" * 64
    provenance = {
        "git_commit": "a" * 40,
        "source_sha256": {"scripts/evaluate_phase8.py": "b" * 64},
    }
    monkeypatch.setattr(evaluator, "_execution_provenance", lambda: provenance)
    monkeypatch.setattr(
        evaluator,
        "verify_phase7_artifacts",
        lambda _root: {"checkpoint_sha256": checkpoint_sha},
    )
    run_id = evaluator.RUN_ID
    manifest_sha = "c" * 64
    run_dir = evaluator.output_root_for_run_id(run_id)

    pairs, attempts = evaluator._load_complete_pairs(
        run_dir,
        run_id,
        manifest_sha,
        context_policy_sha,
        EVALUATION_INPUTS_SHA256,
        resume=False,
    )

    saved = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert pairs == attempts == {}
    assert saved["run_id"] == run_id
    assert saved["run_identity"] == {
        "run_id": run_id,
        "evaluator_git_commit": provenance["git_commit"],
        "evaluator_source_sha256": provenance["source_sha256"]["scripts/evaluate_phase8.py"],
        "validation_manifest_sha256": manifest_sha,
        "evaluation_inputs_sha256": EVALUATION_INPUTS_SHA256,
        "base_model_revision": evaluator.BASE_MODEL_REVISION,
        "lora_checkpoint_sha256": checkpoint_sha,
        "authorization_purpose": evaluator.GPU_INFERENCE_AUTHORIZATION_PURPOSE,
        "gpu_index": 0,
        "context_policy_version": evaluator.PHASE8_CONTEXT_POLICY_VERSION,
        "context_policy_sha256": context_policy_sha,
    }
    assert (run_dir / "pairs").is_dir()
    assert not (tmp_path / "results/raw/phase8_train_validation_3b_paired_v2").exists()


def test_resume_with_another_run_id_cannot_fall_back_to_default_artifacts(monkeypatch, tmp_path):
    monkeypatch.setattr(evaluator, "REPO_ROOT", tmp_path)
    legacy_id = "phase8_train_validation_3b_paired_v2"
    legacy_dir = tmp_path / "results" / "raw" / legacy_id
    legacy_dir.mkdir(parents=True)
    (legacy_dir / "sentinel").write_text("leave intact", encoding="utf-8")

    with pytest.raises(evaluator.Phase8ExecutionError, match="fresh run ID"):
        evaluator.validate_run_id(legacy_id)

    assert (legacy_dir / "sentinel").read_text(encoding="utf-8") == "leave intact"


def test_retry1_output_is_isolated_from_immutable_previous_v3_run(monkeypatch, tmp_path):
    monkeypatch.setattr(evaluator, "REPO_ROOT", tmp_path)
    previous_id = "phase8_train_validation_3b_paired_v3"
    previous_dir = tmp_path / "results" / "raw" / previous_id
    previous_dir.mkdir(parents=True)
    sentinel = previous_dir / "infrastructure_failures.jsonl"
    sentinel.write_text("immutable failed attempt\n", encoding="utf-8")

    retry_dir = evaluator.output_root_for_run_id(evaluator.RUN_ID)
    assert evaluator.RUN_ID == "phase8_train_validation_3b_paired_v3_retry1"
    assert retry_dir == tmp_path / "results" / "raw" / evaluator.RUN_ID
    assert not retry_dir.exists()
    with pytest.raises(evaluator.Phase8ExecutionError, match="fresh run ID"):
        evaluator.validate_run_id(previous_id)
    assert sentinel.read_text(encoding="utf-8") == "immutable failed attempt\n"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("authorization_purpose", evaluator.GPU_SMOKE_AUTHORIZATION_PURPOSE),
        ("gpu_index", 1),
    ],
)
@pytest.mark.skipif(os.name != "posix", reason="private evidence requires POSIX descriptor-relative no-follow access")
def test_resume_rejects_run_identity_with_different_execution_scope(monkeypatch, tmp_path, field, value):
    run_id, run_dir, manifest_sha, _checkpoint_sha, _provenance, _rows = _prepare_resume_artifacts(
        tmp_path, monkeypatch
    )
    metadata_path = run_dir / "run_manifest.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["run_identity"][field] = value
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(evaluator.Phase8ExecutionError, match="identity digest or bound provenance"):
        evaluator._load_complete_pairs(
            run_dir, run_id, manifest_sha, evaluation_inputs_sha256=EVALUATION_INPUTS_SHA256, resume=True
        )


def test_heldout_path_denial_normalizes_absolute_and_traversal_paths():
    heldout = REPO_ROOT / "benchmark/tasks/heldout/task-a/task.yaml"
    assert evaluator._is_denied_heldout_path(str(heldout))
    assert evaluator._is_denied_heldout_path("benchmark/tasks/heldout/task-a/task.yaml")
    assert evaluator._is_denied_heldout_path("benchmark/tasks/heldout/../heldout/task-a/task.yaml")
    assert evaluator._is_denied_heldout_path("benchmark/tasks/train/../heldout/task-a/task.yaml")
    assert not evaluator._is_denied_heldout_path("benchmark/tasks/train/task-a/task.yaml")


def test_heldout_path_denial_rejects_symlink_aliases(monkeypatch, tmp_path):
    root = tmp_path / "workspace"
    heldout = root / "benchmark/tasks/heldout"
    heldout.mkdir(parents=True)
    train = root / "benchmark/tasks/train"
    train.mkdir(parents=True)
    (train / "linked-tasks").symlink_to(heldout, target_is_directory=True)
    monkeypatch.setattr(evaluator, "REPO_ROOT", root)

    assert evaluator._is_denied_heldout_path("benchmark/tasks/train/linked-tasks/task.yaml")


def test_trace_identity_uses_v3_fields_without_extending_public_schema():
    row = _trace_row("task-a", "phase7_lora_3b", 0, 123)

    evaluator._check_row_identity(row, evaluator.RUN_ID, "phase7_lora_3b", "task-a", 0, 123)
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
            return {"ok": True, "output": "VISIBLE_TOOL_OUTPUT", "done": False}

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
        lambda *_args, **_kwargs: SimpleNamespace(
            status=collector.STATUS_OK,
            prompt_tokens=4,
            prompt_token_ids=(1, 2, 3, 4),
            prompt_sha256=collector.prompt_hash((1, 2, 3, 4)),
            rendered_prompt_sha256="b" * 64,
        ),
    )
    monkeypatch.setattr(collector, "_workspace_state_sha256", lambda _path: "b" * 64)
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
                request_output=SimpleNamespace(prompt_token_ids=[1, 2, 3, 4]),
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
        generation_observations = [
            item
            for item in outcome.private_context_evidence["prompt_observations"]
            if item["phase"] == "generation_input"
        ]
        assert generation_observations
        assert all(item["prompt_sha256"] == item["prompt_token_ids_sha256"] for item in generation_observations)
        assert all(
            item["returned_prompt_token_ids_sha256"] == item["prompt_token_ids_sha256"]
            for item in generation_observations
        )

    assert len({id(session) for session in sessions}) == 2
    for client in clients:
        assert len(client.calls) == 2
        serialized = json.dumps(client.calls)
        assert "SECRET_HIDDEN_VERIFIER_OUTPUT" not in serialized
        assert "VISIBLE_TOOL_OUTPUT" in json.dumps(client.calls[1])


def test_failed_initial_context_preflight_never_dispatches_to_model(monkeypatch):
    raw = yaml.safe_load((REPO_ROOT / "configs/eval/baseline_phase6.yaml").read_text(encoding="utf-8"))
    raw["server"]["backend"] = "native_vllm"
    cfg = collector.BaselineConfig(raw)

    class FakeSession:
        max_turns = 2
        done = False

        def __init__(self):
            self.sandbox = SimpleNamespace(
                toolbox=SimpleNamespace(submitted=False, n_calls=0, max_tool_calls=8, log=[]),
                repo_dir=Path("/tmp/phase8-preflight-failure"),
            )

        def grade(self):
            return SimpleNamespace(
                reward=0.0,
                pass_fraction=0.0,
                passed=0,
                collected=0,
                floor_tests=0,
                gates=[],
                submitted=False,
            )

        def close(self):
            return None

    monkeypatch.setattr(collector, "EpisodeSession", SimpleNamespace(open=lambda _task: FakeSession()))
    monkeypatch.setattr(
        collector,
        "preflight",
        lambda *_args, **_kwargs: SimpleNamespace(
            status=collector.STATUS_EXCEEDED,
            prompt_tokens=7000,
            prompt_token_ids=(1, 2, 3),
            prompt_sha256=collector.prompt_hash((1, 2, 3)),
            rendered_prompt_sha256="b" * 64,
            detail="prompt exceeds context capacity",
            budget=SimpleNamespace(
                max_model_len=8192,
                reserved_completion_tokens=1024,
                safety_margin_tokens=64,
                capacity=7104,
            ),
        ),
    )
    monkeypatch.setattr(collector, "collect_patch", lambda *_args: "")
    monkeypatch.setattr(collector, "build_row", lambda **_kwargs: {"termination_reason": "error"})
    monkeypatch.setattr(collector, "_public_context_telemetry", lambda *_args, **_kwargs: {})

    class NeverDispatchClient:
        def create_chat_completion(self, **_kwargs):
            pytest.fail("model generation must not run after failed initial preflight")

    outcome = collector.run_one_rollout(
        cfg=cfg,
        client=NeverDispatchClient(),
        task=SimpleNamespace(id="task-a", data={"instruction": "Do the task."}),
        rollout_id="phase8__task-a__r00",
        rollout_index=0,
        deadline=time.monotonic() + 30,
        tokenizer=object(),
        checkpoint_id=evaluator.CHECKPOINT_ID_BASE,
    )

    assert outcome.infrastructure_failure is not None
    assert outcome.infrastructure_failure["error_type"] == "context_budget_exceeded"
    assert outcome.infrastructure_failure["model_executed"] is False


@pytest.mark.skipif(os.name != "posix", reason="private evidence requires POSIX descriptor-relative no-follow access")
def test_private_context_evidence_is_complete_owner_only_and_immutable(tmp_path):
    evidence = {
        "context_policy_version": evaluator.PHASE8_CONTEXT_POLICY_VERSION,
        "prompt_observations": [{"prompt_sha256": "a" * 64}],
        "tool_evidence": [
            {
                "sequence": 0,
                "call_id": "call-0",
                "tool": "edit_file",
                "arguments": {"old_str": "private source"},
                "output": "private tool output",
                "workspace_state_sha256": "b" * 64,
            }
        ],
    }
    outcome = collector.RolloutOutcome(row={}, private_context_evidence=evidence)

    relative, digest = evaluator._write_private_context_evidence(
        tmp_path,
        evaluator.RUN_ID,
        "c" * 64,
        "d" * 64,
        "base_3b",
        "task-a",
        0,
        123,
        outcome,
    )
    path = tmp_path / relative
    persisted = json.loads(path.read_text(encoding="utf-8"))
    assert stat.S_IMODE(path.stat().st_mode) == trace_module.PRIVATE_MODE
    assert evaluator.sha256_file(path) == digest
    assert persisted["evidence"] == evidence
    with pytest.raises(FileExistsError):
        evaluator._write_private_context_evidence(
            tmp_path,
            evaluator.RUN_ID,
            "c" * 64,
            "d" * 64,
            "base_3b",
            "task-a",
            0,
            123,
            outcome,
        )


@pytest.mark.skipif(os.name != "posix", reason="private evidence requires POSIX descriptor-relative no-follow access")
def test_private_evidence_rejects_parent_symlink_for_write_and_read(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (run_dir / "private_context").symlink_to(outside, target_is_directory=True)

    outcome = collector.RolloutOutcome(row={}, private_context_evidence={"tool_evidence": ["private"]})
    with pytest.raises(evaluator.TraceError, match="private evidence parent"):
        evaluator._write_private_context_evidence(
            run_dir,
            evaluator.RUN_ID,
            "c" * 64,
            "d" * 64,
            "base_3b",
            "task-a",
            0,
            123,
            outcome,
        )
    assert list(outside.iterdir()) == []

    outside_record = outside / "task-a__r00"
    outside_record.mkdir()
    outside_file = outside_record / "base_3b.json"
    outside_file.write_text('{"private":"not to be read"}\n', encoding="utf-8")
    outside_file.chmod(0o600)
    with pytest.raises(trace_module.TraceError, match="private evidence parent"):
        trace_module.secure_read_private_log_immutable(
            run_dir / "private_context" / "task-a__r00" / "base_3b.json",
            root=run_dir,
        )


@pytest.mark.skipif(os.name != "posix", reason="private evidence requires POSIX descriptor-relative no-follow access")
def test_private_evidence_path_replacement_during_write_is_detected_and_cleaned(monkeypatch, tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    original_revalidate = trace_module._revalidate_private_directory_chain
    replaced = False

    def replace_parent_before_revalidation(root, root_identity, components, expected_identities):
        nonlocal replaced
        if not replaced:
            pair_dir = run_dir / "private_context" / "task-a__r00"
            moved_dir = pair_dir.with_name("moved-pair")
            pair_dir.rename(moved_dir)
            pair_dir.symlink_to(outside, target_is_directory=True)
            replaced = True
        return original_revalidate(root, root_identity, components, expected_identities)

    monkeypatch.setattr(trace_module, "_revalidate_private_directory_chain", replace_parent_before_revalidation)
    outcome = collector.RolloutOutcome(row={}, private_context_evidence={"tool_evidence": ["private"]})

    with pytest.raises(trace_module.TraceError, match="parent"):
        evaluator._write_private_context_evidence(
            run_dir,
            evaluator.RUN_ID,
            "c" * 64,
            "d" * 64,
            "base_3b",
            "task-a",
            0,
            123,
            outcome,
        )

    assert replaced
    assert list(outside.iterdir()) == []
    assert list((run_dir / "private_context" / "moved-pair").iterdir()) == []


@pytest.mark.skipif(os.name != "posix", reason="private evidence requires POSIX descriptor-relative no-follow access")
def test_resume_reuses_a_completed_pair_without_loading_or_generating(monkeypatch, tmp_path):
    run_id, run_dir, manifest_sha, checkpoint_sha, _provenance, rows = _prepare_resume_artifacts(tmp_path, monkeypatch)
    before_public = {arm: (run_dir / arm / "rollouts.jsonl").read_bytes() for arm in ("base_3b", "phase7_lora_3b")}
    monkeypatch.setattr(evaluator, "sha256_tree", lambda _path: checkpoint_sha)
    monkeypatch.setattr(evaluator, "run_one_rollout", lambda **_kwargs: pytest.fail("completed pair reran"))
    monkeypatch.setattr(evaluator, "_load_engine", lambda *_args: pytest.fail("resume loaded a model"))
    manifest = {
        "manifest_kind": "phase8_train_only_validation_v3",
        "manifest_version": 3,
        "run_id": run_id,
        "context_policy": {
            "version": evaluator.PHASE8_CONTEXT_POLICY_VERSION,
            "path": evaluator.PHASE8_CONTEXT_POLICY_RELATIVE,
            "sha256": hashlib.sha256(
                (evaluator.REPO_ROOT / evaluator.PHASE8_CONTEXT_POLICY_RELATIVE).read_bytes()
            ).hexdigest(),
        },
        "evaluation_inputs": {"sha256": EVALUATION_INPUTS_SHA256},
        "seed_schedule": [
            {"task_id": "task-a", "rollout_index": 0, "sampling_seed": 123},
            {"task_id": "task-a", "rollout_index": 1, "sampling_seed": 456},
        ],
        "adapter": {"sha256": checkpoint_sha},
    }

    summary = evaluator.run_evaluation(
        manifest,
        {"adapter": tmp_path / "adapter"},
        pair_limit=1,
        resume=True,
        run_id=run_id,
    )

    assert manifest_sha == summary["validation_manifest_sha256"]
    assert summary["run_id"] == run_id
    assert summary["planned_pair_count"] == summary["completed_pair_count"] == 1
    assert summary["final_effect_available"] is False
    assert rows["base_3b"]["agent"]["sampling_seed"] == rows["phase7_lora_3b"]["agent"]["sampling_seed"]
    assert all((run_dir / arm / "rollouts.jsonl").read_bytes() == before_public[arm] for arm in before_public)


@pytest.mark.skipif(os.name != "posix", reason="private evidence requires POSIX descriptor-relative no-follow access")
def test_incomplete_pair_artifact_is_rejected_on_resume(monkeypatch, tmp_path):
    run_id, run_dir, manifest_sha, _checkpoint_sha, _provenance, _rows = _prepare_resume_artifacts(
        tmp_path, monkeypatch, pair_status="incomplete"
    )

    with pytest.raises(evaluator.Phase8ExecutionError, match="incomplete pair artifact"):
        evaluator._load_complete_pairs(
            run_dir, run_id, manifest_sha, evaluation_inputs_sha256=EVALUATION_INPUTS_SHA256, resume=True
        )


@pytest.mark.skipif(os.name != "posix", reason="private evidence requires POSIX descriptor-relative no-follow access")
def test_invalid_attempt_artifact_is_rejected_on_resume(monkeypatch, tmp_path):
    run_id, run_dir, manifest_sha, _checkpoint_sha, _provenance, _rows = _prepare_resume_artifacts(
        tmp_path, monkeypatch
    )
    attempt_path = run_dir / "attempts" / "task-a__r00" / "base_3b.json"
    attempt = json.loads(attempt_path.read_text(encoding="utf-8"))
    attempt["trace_row"]["termination_reason"] = "infrastructure_error"
    attempt["trace_row"]["infrastructure_failure"] = {"error_type": "test"}
    attempt_path.write_text(json.dumps(attempt), encoding="utf-8")

    with pytest.raises(evaluator.Phase8ExecutionError, match="invalid attempt artifact"):
        evaluator._load_complete_pairs(
            run_dir, run_id, manifest_sha, evaluation_inputs_sha256=EVALUATION_INPUTS_SHA256, resume=True
        )


@pytest.mark.skipif(os.name != "posix", reason="private evidence requires POSIX descriptor-relative no-follow access")
def test_non_object_private_sidecar_is_rejected_on_resume(monkeypatch, tmp_path):
    run_id, run_dir, manifest_sha, _checkpoint_sha, _provenance, _rows = _prepare_resume_artifacts(
        tmp_path, monkeypatch
    )
    attempt_path = run_dir / "attempts" / "task-a__r00" / "base_3b.json"
    attempt = json.loads(attempt_path.read_text(encoding="utf-8"))
    private_path = run_dir / attempt["private_context_path"]
    private_path.write_text("[]\n", encoding="utf-8")
    private_path.chmod(0o600)
    attempt["private_context_sha256"] = evaluator.sha256_file(private_path)
    attempt_path.write_text(json.dumps(attempt), encoding="utf-8")

    with pytest.raises(evaluator.Phase8ExecutionError, match="must be a JSON object"):
        evaluator._load_complete_pairs(
            run_dir, run_id, manifest_sha, evaluation_inputs_sha256=EVALUATION_INPUTS_SHA256, resume=True
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("validation_manifest_sha256", "different-manifest", "different validation manifest"),
        ("base_revision", "different-revision", "arm/checkpoint identity"),
        ("adapter_sha256", "different-checkpoint", "arm/checkpoint identity"),
    ],
)
@pytest.mark.skipif(os.name != "posix", reason="private evidence requires POSIX descriptor-relative no-follow access")
def test_resume_rejects_changed_manifest_revision_or_checkpoint(monkeypatch, tmp_path, field, value, message):
    run_id, run_dir, manifest_sha, _checkpoint_sha, _provenance, _rows = _prepare_resume_artifacts(
        tmp_path, monkeypatch
    )
    metadata_path = run_dir / "run_manifest.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata[field] = value
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(evaluator.Phase8ExecutionError, match=message):
        evaluator._load_complete_pairs(
            run_dir, run_id, manifest_sha, evaluation_inputs_sha256=EVALUATION_INPUTS_SHA256, resume=True
        )


@pytest.mark.skipif(os.name != "posix", reason="private evidence requires POSIX descriptor-relative no-follow access")
def test_resume_rejects_changed_evaluation_input_fingerprint(monkeypatch, tmp_path):
    run_id, run_dir, manifest_sha, _checkpoint_sha, _provenance, _rows = _prepare_resume_artifacts(
        tmp_path, monkeypatch
    )
    with pytest.raises(evaluator.Phase8ExecutionError, match="different evaluation inputs"):
        evaluator._load_complete_pairs(run_dir, run_id, manifest_sha, evaluation_inputs_sha256="0" * 64, resume=True)


@pytest.mark.skipif(os.name != "posix", reason="private evidence requires POSIX descriptor-relative no-follow access")
def test_resume_rejects_changed_execution_source_hash(monkeypatch, tmp_path):
    run_id, run_dir, manifest_sha, _checkpoint_sha, _provenance, _rows = _prepare_resume_artifacts(
        tmp_path, monkeypatch
    )
    metadata_path = run_dir / "run_manifest.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["execution_source_sha256"] = {"evaluator": "changed-source"}
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(evaluator.Phase8ExecutionError, match="different evaluator code provenance"):
        evaluator._load_complete_pairs(
            run_dir, run_id, manifest_sha, evaluation_inputs_sha256=EVALUATION_INPUTS_SHA256, resume=True
        )


@pytest.mark.skipif(os.name != "posix", reason="private evidence requires POSIX descriptor-relative no-follow access")
def test_resume_rejects_saved_artifacts_with_a_different_run_id(monkeypatch, tmp_path):
    run_id, run_dir, manifest_sha, _checkpoint_sha, _provenance, _rows = _prepare_resume_artifacts(
        tmp_path, monkeypatch
    )
    metadata_path = run_dir / "run_manifest.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["run_id"] = "phase8_other_run"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(evaluator.Phase8ExecutionError, match="different run identity"):
        evaluator._load_complete_pairs(
            run_dir, run_id, manifest_sha, evaluation_inputs_sha256=EVALUATION_INPUTS_SHA256, resume=True
        )


@pytest.mark.skipif(os.name != "posix", reason="private evidence requires POSIX descriptor-relative no-follow access")
def test_resume_rejects_pair_seed_that_differs_from_frozen_schedule(monkeypatch, tmp_path):
    run_id, run_dir, manifest_sha, checkpoint_sha, _provenance, _rows = _prepare_resume_artifacts(tmp_path, monkeypatch)
    monkeypatch.setattr(evaluator, "sha256_tree", lambda _path: checkpoint_sha)
    monkeypatch.setattr(evaluator, "run_one_rollout", lambda **_kwargs: pytest.fail("seed mismatch ran inference"))
    manifest = {
        "manifest_kind": "phase8_train_only_validation_v3",
        "manifest_version": 3,
        "run_id": run_id,
        "context_policy": {
            "version": evaluator.PHASE8_CONTEXT_POLICY_VERSION,
            "path": evaluator.PHASE8_CONTEXT_POLICY_RELATIVE,
            "sha256": hashlib.sha256(
                (evaluator.REPO_ROOT / evaluator.PHASE8_CONTEXT_POLICY_RELATIVE).read_bytes()
            ).hexdigest(),
        },
        "evaluation_inputs": {"sha256": EVALUATION_INPUTS_SHA256},
        "seed_schedule": [{"task_id": "task-a", "rollout_index": 0, "sampling_seed": 999}],
        "adapter": {"sha256": checkpoint_sha},
    }

    with pytest.raises(evaluator.Phase8ExecutionError, match="pair seed disagrees"):
        evaluator.run_evaluation(
            manifest,
            {"adapter": tmp_path / "adapter"},
            pair_limit=1,
            resume=True,
            run_id=run_id,
        )


@pytest.mark.skipif(os.name != "posix", reason="private evidence requires POSIX descriptor-relative no-follow access")
def test_public_trace_mismatch_is_not_overwritten(monkeypatch, tmp_path):
    expected = _trace_row("task-a", "base_3b", 0, 123)
    existing = _trace_row("task-a", "base_3b", 1, 456)
    public_path = tmp_path / "base_3b" / "rollouts.jsonl"
    write_jsonl([existing], public_path)
    original_bytes = public_path.read_bytes()
    attempts = {
        "task-a__r00": {
            "base_3b": {
                "trace_row": expected,
            }
        }
    }

    with pytest.raises(evaluator.Phase8ExecutionError, match="disagrees with immutable attempts"):
        evaluator._rebuild_public_traces(tmp_path, attempts)

    assert public_path.read_bytes() == original_bytes


def test_direct_gpu_entry_points_require_external_authorization(monkeypatch):
    with pytest.raises(evaluator.Phase8ExecutionError, match="externally issued authorization"):
        evaluator._load_engine({}, {}, authorization_file=None)
    with pytest.raises(evaluator.Phase8ExecutionError, match="externally issued authorization"):
        evaluator.run_evaluation(
            {},
            {},
            pair_limit=1,
            resume=False,
        )


@pytest.mark.skipif(os.name != "posix", reason="private evidence requires POSIX descriptor-relative no-follow access")
def test_attempt_writer_rejects_parent_symlink_redirection(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (run_dir / "attempts").symlink_to(outside, target_is_directory=True)

    with pytest.raises(trace_module.TraceError, match="artifact parent"):
        evaluator._write_attempt(
            run_dir,
            evaluator.RUN_ID,
            "a" * 64,
            "base_3b",
            "task-a",
            0,
            123,
            {},
            context_policy_sha256="b" * 64,
            private_context_path="private_context/task-a__r00/base_3b.json",
            private_context_sha256="c" * 64,
            prompt_observations=[],
        )

    assert list(outside.iterdir()) == []


@pytest.mark.skipif(os.name != "posix", reason="private evidence requires POSIX descriptor-relative no-follow access")
def test_pair_writer_rejects_parent_symlink_redirection(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (run_dir / "pairs").symlink_to(outside, target_is_directory=True)

    with pytest.raises(trace_module.TraceError, match="artifact parent"):
        evaluator._write_pair(
            run_dir,
            {"task_id": "task-a", "rollout_index": 0},
        )

    assert list(outside.iterdir()) == []


@pytest.mark.skipif(os.name != "posix", reason="private evidence requires POSIX descriptor-relative no-follow access")
def test_failure_writer_rejects_symlinked_leaf(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    outside = tmp_path / "outside.jsonl"
    outside.write_text("untouched\n", encoding="utf-8")
    (run_dir / "infrastructure_failures.jsonl").symlink_to(outside)

    with pytest.raises(trace_module.TraceError, match="append-only artifact"):
        evaluator._persist_failure(
            run_dir,
            evaluator.RUN_ID,
            "base_3b",
            collector.RolloutOutcome(row={}, infrastructure_failure={"error_type": "test"}),
            "task-a",
            0,
            123,
            context_policy_sha256="a" * 64,
            private_context_path="private_context/task-a__r00/base_3b.json",
            private_context_sha256="b" * 64,
        )

    assert outside.read_text(encoding="utf-8") == "untouched\n"


@pytest.mark.skipif(os.name != "posix", reason="private evidence requires POSIX descriptor-relative no-follow access")
def test_failure_writer_rejects_hard_linked_leaf(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    outside = tmp_path / "outside.jsonl"
    outside.write_text("untouched\n", encoding="utf-8")
    (run_dir / "infrastructure_failures.jsonl").hardlink_to(outside)

    with pytest.raises(trace_module.TraceError, match="single-link regular file"):
        evaluator._persist_failure(
            run_dir,
            evaluator.RUN_ID,
            "base_3b",
            collector.RolloutOutcome(row={}, infrastructure_failure={"error_type": "test"}),
            "task-a",
            0,
            123,
            context_policy_sha256="a" * 64,
            private_context_path="private_context/task-a__r00/base_3b.json",
            private_context_sha256="b" * 64,
        )

    assert outside.read_text(encoding="utf-8") == "untouched\n"


def test_public_trace_rebuild_rejects_parent_symlink_redirection(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "rollouts.jsonl"
    sentinel.write_text("not a public trace\n", encoding="utf-8")
    (run_dir / "base_3b").symlink_to(outside, target_is_directory=True)

    with pytest.raises(evaluator.Phase8ExecutionError, match="public trace path is unsafe"):
        evaluator._rebuild_public_traces(run_dir, {})

    assert sentinel.read_text(encoding="utf-8") == "not a public trace\n"


def test_public_trace_rebuild_rejects_symlinked_leaf(tmp_path):
    run_dir = tmp_path / "run"
    (run_dir / "base_3b").mkdir(parents=True)
    outside = tmp_path / "outside.jsonl"
    outside.write_text("untouched\n", encoding="utf-8")
    (run_dir / "base_3b" / "rollouts.jsonl").symlink_to(outside)

    with pytest.raises(evaluator.Phase8ExecutionError, match="public trace path is unsafe"):
        evaluator._rebuild_public_traces(run_dir, {})

    assert outside.read_text(encoding="utf-8") == "untouched\n"


@pytest.mark.skipif(os.name != "posix", reason="private evidence requires POSIX descriptor-relative no-follow access")
def test_run_directory_creation_rejects_symlinked_ancestor(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (tmp_path / "results").symlink_to(outside, target_is_directory=True)

    with pytest.raises(trace_module.TraceError, match="artifact parent"):
        trace_module.secure_create_directory_beneath(
            tmp_path / "results" / "raw" / evaluator.RUN_ID,
            root=tmp_path,
        )

    assert list(outside.iterdir()) == []


@pytest.mark.skipif(os.name != "posix", reason="private evidence requires POSIX descriptor-relative no-follow access")
def test_attempt_writer_detects_parent_replacement_before_publication(monkeypatch, tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    original_revalidate = trace_module._revalidate_artifact_parent_chain
    replaced = False

    def replace_parent(root, root_identity, components, expected_identities):
        nonlocal replaced
        if not replaced and components == ("attempts", "task-a__r00"):
            directory = run_dir / "attempts" / "task-a__r00"
            moved = directory.with_name("moved-attempt")
            directory.rename(moved)
            directory.symlink_to(outside, target_is_directory=True)
            replaced = True
        return original_revalidate(root, root_identity, components, expected_identities)

    monkeypatch.setattr(trace_module, "_revalidate_artifact_parent_chain", replace_parent)
    with pytest.raises(trace_module.TraceError, match="artifact parent"):
        evaluator._write_attempt(
            run_dir,
            evaluator.RUN_ID,
            "a" * 64,
            "base_3b",
            "task-a",
            0,
            123,
            {},
            context_policy_sha256="b" * 64,
            private_context_path="private_context/task-a__r00/base_3b.json",
            private_context_sha256="c" * 64,
            prompt_observations=[],
        )

    assert replaced
    assert list(outside.iterdir()) == []
    assert list((run_dir / "attempts" / "moved-attempt").iterdir()) == []


def test_prompt_evidence_labels_rendered_hash_as_telemetry_and_keeps_ids_private():
    token_ids = [2, 17, 91]
    token_sha = evaluator.prompt_hash(token_ids)
    evidence = {
        "prompt_observations": [
            {
                "turn_index": 0,
                "phase": "generation_input",
                "canonical_prompt_token_ids": token_ids,
                "prompt_tokens": len(token_ids),
                "prompt_sha256": token_sha,
                "prompt_token_ids_sha256": token_sha,
                "returned_prompt_token_ids_sha256": token_sha,
                "runtime_rendered_prompt_sha256": "f" * 64,
            }
        ]
    }

    public = evaluator._validate_private_prompt_observations(evidence)

    assert public[0]["runtime_rendered_prompt_sha256"] == "f" * 64
    assert "rendered_prompt_sha256" not in public[0]
    assert "canonical_prompt_token_ids" not in public[0]
    assert public[0]["prompt_token_ids_sha256"] == token_sha


@pytest.mark.skipif(os.name != "posix", reason="private evidence requires POSIX descriptor-relative no-follow access")
def test_duplicate_pair_identity_is_rejected_on_resume(monkeypatch, tmp_path):
    run_id, run_dir, manifest_sha, _checkpoint_sha, _provenance, _rows = _prepare_resume_artifacts(
        tmp_path, monkeypatch
    )
    duplicate = json.loads((run_dir / "pairs" / "task-a__r00.json").read_text(encoding="utf-8"))
    (run_dir / "pairs" / "duplicate.json").write_text(json.dumps(duplicate), encoding="utf-8")

    with pytest.raises(evaluator.Phase8ExecutionError, match="duplicate or mismatched pair artifact"):
        evaluator._load_complete_pairs(
            run_dir, run_id, manifest_sha, evaluation_inputs_sha256=EVALUATION_INPUTS_SHA256, resume=True
        )
