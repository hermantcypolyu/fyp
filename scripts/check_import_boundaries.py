"""AST-based import-boundary lint for the module responsibility matrix.

Enforces docs/MODULE_BOUNDARIES.md. Scans implementation modules only:
test files (any ``tests/`` directory) and ``benchmark/tasks/**`` (vendored
task-fixture repositories, not project modules) are excluded.

Run: ``uv run python scripts/check_import_boundaries.py`` (exit 1 on any
violation). The checker is importable for tests; see
``analysis/tests/test_import_boundaries.py``.
"""

from __future__ import annotations

import argparse
import ast
import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT_PACKAGES = ("benchmark", "envs", "rewards", "analysis", "training", "scripts")

# Project packages each package may import (itself always included).
ALLOWED_PROJECT_IMPORTS: dict[str, frozenset[str]] = {
    "benchmark": frozenset({"benchmark"}),
    "rewards": frozenset({"rewards"}),
    "envs": frozenset({"benchmark", "envs", "rewards"}),
    "analysis": frozenset({"analysis", "rewards"}),
    "training": frozenset({"training"}),
    "scripts": frozenset(PROJECT_PACKAGES),
}

# GPU-training frameworks: training orchestration and CLI entry points only.
GPU_FRAMEWORKS = frozenset({"torch", "vllm", "trl", "nemo_rl", "unsloth"})
GPU_FRAMEWORK_SOURCES = frozenset({"training", "scripts"})

# Gym-layer frameworks: sandbox/gym integration and CLI entry points only.
GYM_FRAMEWORKS = frozenset({"nemo_gym", "responses_api_agents", "resources_servers"})
GYM_FRAMEWORK_SOURCES = frozenset({"envs", "scripts"})

# Exact grandfathered violations (source file, imported module). Each entry
# needs a documented rationale in docs/MODULE_BOUNDARIES.md and an ADR for
# any change; never broaden to a directory or package wildcard.
GRANDFATHERED: frozenset[tuple[str, str]] = frozenset(
    {("envs/coding_env/swe_gym_verifier.py", "scripts.verify_swe_gym_pilot")}
)

EXCLUDED_DIR_NAMES = frozenset({"__pycache__", "tests"})


@dataclass(frozen=True)
class Violation:
    path: str  # repository-relative
    line: int
    source_package: str
    imported_module: str
    reason: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.source_package} imports {self.imported_module} ({self.reason})"


def _is_excluded(path: Path) -> bool:
    parts = path.parts
    if any(part in EXCLUDED_DIR_NAMES for part in parts):
        return True
    return len(parts) >= 2 and parts[0] == "benchmark" and parts[1] == "tasks"


def iter_python_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for package in PROJECT_PACKAGES:
        base = root / package
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            if not _is_excluded(path.relative_to(root)):
                files.append(path)
    return files


def _file_package(path: Path, root: Path) -> str:
    """Dotted package containing the file (its directory chain)."""
    return ".".join(path.relative_to(root).parts[:-1])


def _resolve(node: ast.ImportFrom, file_package: str) -> str | None:
    """Resolve a (possibly relative) import to an absolute dotted module.

    Returns None when a relative import escapes the repository root.
    """
    if node.level == 0:
        return node.module or ""
    parts = file_package.split(".") if file_package else []
    keep = len(parts) - (node.level - 1)
    if keep < 0:
        return None
    base = ".".join(parts[:keep])
    if not base:
        return node.module or ""
    return f"{base}.{node.module}" if node.module else base


def check_file(path: Path, root: Path) -> list[Violation]:
    rel = path.relative_to(root).as_posix()
    source_package = _file_package(path, root).split(".")[0]
    violations: list[Violation] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            targets = [(alias.name, node.lineno) for alias in node.names if alias.name]
        elif isinstance(node, ast.ImportFrom):
            resolved = _resolve(node, _file_package(path, root))
            if resolved is None:
                violations.append(
                    Violation(rel, node.lineno, source_package, "", "relative import escapes repository root")
                )
                continue
            targets = [(resolved, node.lineno)]
        else:
            continue
        for imported, line in targets:
            top = imported.split(".")[0]
            if (rel, imported) in GRANDFATHERED:
                continue
            if top in PROJECT_PACKAGES:
                if top not in ALLOWED_PROJECT_IMPORTS[source_package]:
                    violations.append(
                        Violation(
                            rel,
                            line,
                            source_package,
                            imported,
                            f"{source_package} may not import {top} "
                            f"(allowed: {sorted(ALLOWED_PROJECT_IMPORTS[source_package])})",
                        )
                    )
            elif top in GPU_FRAMEWORKS and source_package not in GPU_FRAMEWORK_SOURCES:
                violations.append(
                    Violation(
                        rel,
                        line,
                        source_package,
                        imported,
                        f"GPU framework {top} allowed only in {sorted(GPU_FRAMEWORK_SOURCES)}",
                    )
                )
            elif top in GYM_FRAMEWORKS and source_package not in GYM_FRAMEWORK_SOURCES:
                violations.append(
                    Violation(
                        rel,
                        line,
                        source_package,
                        imported,
                        f"gym framework {top} allowed only in {sorted(GYM_FRAMEWORK_SOURCES)}",
                    )
                )
    return violations


def check_import_boundaries(root: Path) -> list[Violation]:
    violations: list[Violation] = []
    for path in iter_python_files(root):
        violations.extend(check_file(path, root))
    return sorted(violations, key=lambda v: (v.path, v.line, v.imported_module))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="repository root (default: parent of this script's directory)",
    )
    args = parser.parse_args(argv)
    violations = check_import_boundaries(args.root)
    if violations:
        for violation in violations:
            print(violation)
        return 1
    print("Import boundaries OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
