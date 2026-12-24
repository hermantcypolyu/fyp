import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.check_import_boundaries import (  # noqa: E402
    check_import_boundaries,
    main,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write(root: Path, rel: str, content: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _violations(root: Path):
    return check_import_boundaries(root)


def test_real_repository_has_no_violations():
    assert _violations(REPO_ROOT) == []
    assert main(["--root", str(REPO_ROOT)]) == 0


def test_direct_import_violation(tmp_path):
    _write(tmp_path, "rewards/r.py", "import envs.coding_env.session\n")
    violations = _violations(tmp_path)
    assert len(violations) == 1
    assert violations[0].path == "rewards/r.py"
    assert violations[0].imported_module == "envs.coding_env.session"


def test_aliased_import_violation(tmp_path):
    _write(tmp_path, "rewards/r.py", "import envs.coding_env.session as sess\n")
    assert len(_violations(tmp_path)) == 1


def test_from_import_violation(tmp_path):
    _write(tmp_path, "envs/x.py", "from training.grpo_math import GRPOConfig\n")
    assert len(_violations(tmp_path)) == 1


def test_relative_import_escaping_package_is_violation(tmp_path):
    _write(tmp_path, "rewards/sub/mod.py", "from ...envs.coding_env import session\n")
    violations = _violations(tmp_path)
    assert len(violations) == 1
    assert violations[0].imported_module == "envs.coding_env"


def test_relative_import_within_package_is_allowed(tmp_path):
    _write(tmp_path, "rewards/sub/helper.py", "")
    _write(tmp_path, "rewards/sub/mod.py", "from . import helper\nfrom .helper import X\n")
    assert _violations(tmp_path) == []


def test_allowed_cross_package_imports(tmp_path):
    _write(tmp_path, "envs/x.py", "from benchmark.tools.task_loader import load\nfrom rewards.compose import compose\n")
    _write(tmp_path, "analysis/x.py", "from rewards.compose import compose\n")
    assert _violations(tmp_path) == []


@pytest.mark.parametrize("source,framework", [("analysis", "torch"), ("rewards", "vllm"), ("envs", "trl")])
def test_gpu_framework_outside_training_and_scripts(tmp_path, source, framework):
    _write(tmp_path, f"{source}/x.py", f"import {framework}\n")
    assert len(_violations(tmp_path)) == 1


def test_gpu_framework_allowed_in_training(tmp_path):
    _write(tmp_path, "training/x.py", "import torch\nimport vllm\n")
    assert _violations(tmp_path) == []


def test_gym_framework_outside_envs_and_scripts(tmp_path):
    _write(tmp_path, "rewards/x.py", "import nemo_gym\n")
    assert len(_violations(tmp_path)) == 1


def test_grandfathered_import_accepted(tmp_path):
    _write(
        tmp_path,
        "envs/coding_env/swe_gym_verifier.py",
        "from scripts.verify_swe_gym_pilot import pilot\n",
    )
    assert _violations(tmp_path) == []


@pytest.mark.parametrize(
    "rel,content",
    [
        ("envs/coding_env/swe_gym_verifier.py", "from scripts.other import thing\n"),
        ("envs/other.py", "from scripts.verify_swe_gym_pilot import pilot\n"),
    ],
)
def test_grandfathered_exception_is_exact(tmp_path, rel, content):
    _write(tmp_path, rel, content)
    assert len(_violations(tmp_path)) == 1


def test_test_files_are_exempt(tmp_path):
    _write(tmp_path, "rewards/tests/test_x.py", "import envs.coding_env.session\nimport torch\n")
    assert _violations(tmp_path) == []


def test_benchmark_tasks_fixtures_are_exempt(tmp_path):
    _write(tmp_path, "benchmark/tasks/heldout/demo/repo/x.py", "import torch\nimport envs.x\n")
    assert _violations(tmp_path) == []


def test_main_returns_1_on_violation(tmp_path):
    _write(tmp_path, "rewards/r.py", "import analysis.versions\n")
    assert main(["--root", str(tmp_path)]) == 1
