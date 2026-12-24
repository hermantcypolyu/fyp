import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.check_security import (  # noqa: E402
    check_security,
    load_allowlist,
    main,
    scan_text,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

ALLOWLIST = "version: 1\ngrandfathered: []\n"


def _write(root: Path, rel: str, content: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _allowlist(root: Path) -> Path:
    path = root / "configs/security_allowlist.yaml"
    _write(root, "configs/security_allowlist.yaml", ALLOWLIST)
    return path


def test_real_repository_is_clean():
    assert check_security(REPO_ROOT) == []
    assert main(["--root", str(REPO_ROOT)]) == 0


@pytest.mark.parametrize(
    "secret",
    [
        "sk-" + "A" * 32,
        "ghp_" + "a" * 36,
        "gho_" + "a" * 36,
        "github_pat_" + "a" * 30,
        "AKIA" + "1" * 16,
        "-----BEGIN " + "RSA PRIVATE KEY-----",
    ],
)
def test_detects_secrets(secret):
    findings = scan_text(f"key = '{secret}'\n")
    assert findings and findings[0][0] == 1


def test_credential_assignment_detected():
    assert scan_text("api_" + 'key = "live-secret-value-123"\n')
    assert scan_text("pass" + "word: 'hunter2-hunter2'\n")


@pytest.mark.parametrize(
    "line",
    [
        'api_key = "placeholder"\n',
        'api_key = "${OPENAI_API_KEY}"\n',
        'api_key = os.environ["OPENAI_API_KEY"]\n',
        'api_key = "your-api-key"\n',
    ],
)
def test_placeholder_and_env_credentials_allowed(line):
    assert scan_text(line) == []


def test_detects_absolute_paths():
    # Path literals are assembled at runtime so this file itself stays
    # clean under the scanner it tests.
    assert scan_text("model at " + "/" + "home/alice/models/thing\n")
    assert scan_text("venv at " + "/" + "Users/alice/.venv/bin/python\n")
    assert scan_text(r"binary at C:" + r"\Program Files\app\run.exe" + "\n")
    assert scan_text("binary at D:" + "/tools/run.exe\n")


@pytest.mark.parametrize(
    "ip",
    ["192." + "168.1.10", "10." + "0.0.5", "172." + "16.0.2"],
)
def test_detects_private_network_endpoints(ip):
    assert scan_text(f"base_url: http://{ip}:8000/v1\n")


@pytest.mark.parametrize(
    "line",
    [
        "base_url: http://localhost:8000/v1\n",
        "base_url: http://127.0.0.1:8010/v1\n",
        "base_url: https://api.example.com/v1\n",
        "model: Qwen/Qwen2.5-Coder-1.5B-Instruct\n",
        "PATH: /usr/bin:/bin:/usr/local/bin\n",
    ],
)
def test_allowed_paths_and_endpoints(line):
    assert scan_text(line) == []


def test_check_security_flags_temp_tree(tmp_path):
    _write(tmp_path, "code.py", f'token = "{"sk-" + "B" * 32}"\n')
    assert check_security(tmp_path, _allowlist(tmp_path))
    assert main(["--root", str(tmp_path)]) == 1


def test_hash_bound_allowlist_suppresses_exact_file(tmp_path, monkeypatch):
    import hashlib

    rel = "docs/historical.md"
    _write(tmp_path, rel, "see " + "/" + "home/alice/models/thing\n")
    digest = hashlib.sha256((tmp_path / rel).read_bytes()).hexdigest()
    allow = (
        "version: 1\ngrandfathered:\n"
        f"  - path: {rel}\n    sha256: {digest}\n"
        "    reason: historical report\n    provenance: Phase 6B\n"
        "    status: grandfathered\n"
    )
    path = tmp_path / "configs/security_allowlist.yaml"
    _write(tmp_path, "configs/security_allowlist.yaml", allow)
    assert check_security(tmp_path, path) == []

    # Editing the file revives the finding.
    _write(tmp_path, rel, "see " + "/" + "home/bob/models/other\n")
    assert check_security(tmp_path, path)


def test_missing_allowlist_fails_closed(tmp_path):
    with pytest.raises(SystemExit):
        load_allowlist(tmp_path / "configs/security_allowlist.yaml")


def test_malformed_allowlist_entry_rejected(tmp_path):
    path = tmp_path / "allow.yaml"
    path.write_text("version: 1\ngrandfathered:\n  - path: docs/x.md\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        load_allowlist(path)
