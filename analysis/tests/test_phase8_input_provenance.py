from __future__ import annotations

import os
from pathlib import Path

import pytest

from scripts import phase8_cpu_preflight as preflight

RUNTIME_PATHS = (
    "pyproject.toml",
    "uv.lock",
    "benchmark/schema/task.schema.json",
)
TASK_ID = "task_a"


def _repository(root: Path) -> Path:
    task_root = root / "benchmark" / "tasks" / "train" / TASK_ID
    (task_root / "repo" / "src").mkdir(parents=True)
    (task_root / "tests").mkdir()
    (task_root / "smoke").mkdir()
    (task_root / "solutions").mkdir()
    (task_root / "task.yaml").write_text("id: task_a\n", encoding="utf-8")
    (task_root / "repo" / "src" / "module.py").write_text("VALUE = 1\n", encoding="utf-8")
    (task_root / "tests" / "test_module.py").write_text("def test_value(): pass\n", encoding="utf-8")
    (task_root / "smoke" / "test_smoke.py").write_text("def test_smoke(): pass\n", encoding="utf-8")
    (task_root / "solutions" / "fix.patch").write_text("solution\n", encoding="utf-8")
    for relative in RUNTIME_PATHS:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"runtime input: {relative}\n", encoding="utf-8")
    return root


def _record(root: Path) -> dict:
    return preflight._evaluation_inputs_record(
        [TASK_ID],
        repo_root=root,
        runtime_paths=RUNTIME_PATHS,
    )


@pytest.mark.skipif(
    os.name != "posix", reason="evaluation input hashing requires POSIX descriptor-relative no-follow access"
)
def test_evaluation_input_fingerprint_is_canonical_and_deterministic(tmp_path):
    root = _repository(tmp_path)
    first = _record(root)
    second = _record(root)

    assert first == second
    assert list(first["files_sha256"]) == sorted(first["files_sha256"])
    assert first["files_sha256"]["benchmark/tasks/train/task_a/repo/src/module.py"]
    assert first["files_sha256"]["benchmark/tasks/train/task_a/tests/test_module.py"]
    assert first["files_sha256"]["benchmark/tasks/train/task_a/smoke/test_smoke.py"]
    assert first["files_sha256"]["benchmark/tasks/train/task_a/solutions/fix.patch"]
    preflight._verify_evaluation_inputs(first, [TASK_ID], repo_root=root, runtime_paths=RUNTIME_PATHS)


@pytest.mark.parametrize(
    "relative",
    [
        "benchmark/tasks/train/task_a/repo/src/module.py",
        "benchmark/tasks/train/task_a/tests/test_module.py",
    ],
)
@pytest.mark.skipif(
    os.name != "posix", reason="evaluation input hashing requires POSIX descriptor-relative no-follow access"
)
def test_task_repository_and_test_changes_invalidate_fingerprint(tmp_path, relative):
    root = _repository(tmp_path)
    frozen = _record(root)
    (root / relative).write_text("changed after freeze\n", encoding="utf-8")

    with pytest.raises(preflight.Phase8ProtocolError, match="fingerprint mismatch"):
        preflight._verify_evaluation_inputs(frozen, [TASK_ID], repo_root=root, runtime_paths=RUNTIME_PATHS)


@pytest.mark.skipif(
    os.name != "posix", reason="evaluation input hashing requires POSIX descriptor-relative no-follow access"
)
@pytest.mark.parametrize("operation", ["add", "delete"])
def test_added_or_deleted_task_file_invalidates_fingerprint(tmp_path, operation):
    root = _repository(tmp_path)
    frozen = _record(root)
    target = root / "benchmark/tasks/train/task_a/repo/extra.py"
    if operation == "add":
        target.write_text("ADDED = True\n", encoding="utf-8")
    else:
        target = root / "benchmark/tasks/train/task_a/tests/test_module.py"
        target.unlink()

    with pytest.raises(preflight.Phase8ProtocolError, match="fingerprint mismatch"):
        preflight._verify_evaluation_inputs(frozen, [TASK_ID], repo_root=root, runtime_paths=RUNTIME_PATHS)


@pytest.mark.skipif(
    os.name != "posix", reason="evaluation input hashing requires POSIX descriptor-relative no-follow access"
)
def test_runtime_dependency_change_invalidates_fingerprint(tmp_path):
    root = _repository(tmp_path)
    frozen = _record(root)
    (root / "uv.lock").write_text("changed dependency resolution\n", encoding="utf-8")

    with pytest.raises(preflight.Phase8ProtocolError, match="fingerprint mismatch"):
        preflight._verify_evaluation_inputs(frozen, [TASK_ID], repo_root=root, runtime_paths=RUNTIME_PATHS)


@pytest.mark.skipif(os.name != "posix", reason="descriptor-relative no-follow hashing is POSIX-specific")
def test_symlinked_task_input_is_rejected(tmp_path):
    root = _repository(tmp_path)
    external = tmp_path / "external.py"
    external.write_text("OUTSIDE = True\n", encoding="utf-8")
    task_file = root / "benchmark/tasks/train/task_a/repo/src/external.py"
    task_file.symlink_to(external)

    with pytest.raises(preflight.Phase8ProtocolError, match="symlinked evaluation task input"):
        _record(root)


@pytest.mark.skipif(os.name != "posix", reason="special-file test requires POSIX FIFO")
def test_special_task_input_is_rejected(tmp_path):
    root = _repository(tmp_path)
    os.mkfifo(root / "benchmark/tasks/train/task_a/repo/src/pipe")

    with pytest.raises(preflight.Phase8ProtocolError, match="special evaluation task input"):
        _record(root)


@pytest.mark.skipif(
    os.name != "posix", reason="evaluation input hashing requires POSIX descriptor-relative no-follow access"
)
def test_task_tree_membership_change_during_hashing_is_rejected(monkeypatch, tmp_path):
    root = _repository(tmp_path)
    original_hash = preflight._hash_input_file_at
    injected = False

    def add_task_file_during_hashing(parent_fd, name, relative_path, expected_stat):
        nonlocal injected
        digest = original_hash(parent_fd, name, relative_path, expected_stat)
        if not injected:
            (root / "benchmark/tasks/train/task_a/repo/src/concurrent.py").write_text(
                "ADDED_DURING_HASH = True\n",
                encoding="utf-8",
            )
            injected = True
        return digest

    monkeypatch.setattr(preflight, "_hash_input_file_at", add_task_file_during_hashing)
    with pytest.raises(preflight.Phase8ProtocolError, match="inventory changed"):
        _record(root)

    assert injected
