"""Security lint for tracked files: secrets, machine-specific absolute
paths, and prohibited local endpoints.

Run via ``make security`` (part of the fast check). Scans every file listed
by ``git ls-files`` under the repository root, skipping binary files.

Grandfathered findings are suppressed only when both the repository-relative
path and the exact file SHA-256 match an entry in
``configs/security_allowlist.yaml``. A content change therefore revives the
finding. The scanner fails closed: a missing allowlist is an error.

Exits 0 when clean, 1 on findings, 2 on scanner configuration errors.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
import sys
from pathlib import Path

DEFAULT_ALLOWLIST = Path("configs/security_allowlist.yaml")
BINARY_PROBE_BYTES = 8192

SECRET_PATTERNS = [
    ("openai-style key", re.compile(r"(?<![A-Za-z])sk-[A-Za-z0-9_-]{20,}")),
    ("github token", re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}")),
    ("github fine-grained PAT", re.compile(r"github_pat_[A-Za-z0-9_]{20,}")),
    ("aws access key id", re.compile(r"AKIA[0-9A-Z]{16}")),
    (
        "private key block",
        re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |PGP )?PRIVATE KEY-----"),
    ),
]

CREDENTIAL_ASSIGNMENT = re.compile(
    r"(?i)\b(?:api[_-]?key|secret|password|passwd|access[_-]?token|client[_-]?secret)"
    r"\s*[:=]\s*[\"']([^\"'\n]{8,})[\"']"
)
PLACEHOLDER_VALUES = {
    "placeholder",
    "example",
    "redacted",
    "changeme",
    "none",
    "null",
    "your-api-key",
    "your_api_key",
    "insert-your-key-here",
    "dummy",
    "fake",
    "sample",
    "test",
}
ENV_REFERENCE_MARKERS = ("os.environ", "getenv", "${", "$(")

# Machine-specific absolute paths. POSIX: /home/<user>/<...>, /Users/<user>/<...>,
# /root/<...>, /mnt/<...>/<...>. Windows: <drive>:\... or <drive>:/...
POSIX_ABSOLUTE_PATH = re.compile(
    r"/(?:home|Users|root)/[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)+"
    r"|/mnt/[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)+"
)
WINDOWS_ABSOLUTE_PATH = re.compile(r"\b[A-Za-z]:[\\/][^\s\"'`<]+")

# URLs pointing at private-network addresses. localhost / 127.0.0.1 are allowed.
PRIVATE_ENDPOINT = re.compile(
    r"https?://(?:10\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+"
    r"|172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+)(?::\d+)?"
)


def _is_placeholder(value: str) -> bool:
    lowered = value.strip().lower()
    return (
        lowered in PLACEHOLDER_VALUES
        or lowered.startswith(("xxx", "yyy", "zzz", "your-", "your_", "<", "$"))
        or lowered.endswith(("_here", "-here"))
    )


def scan_text(text: str) -> list[tuple[int, str]]:
    """Return (line_number, rule) findings for a single text blob."""
    findings: list[tuple[int, str]] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for rule, pattern in SECRET_PATTERNS:
            if pattern.search(line):
                findings.append((lineno, rule))
        if not any(marker in line for marker in ENV_REFERENCE_MARKERS):
            for match in CREDENTIAL_ASSIGNMENT.finditer(line):
                if not _is_placeholder(match.group(1)):
                    findings.append((lineno, "credential assignment"))
        if POSIX_ABSOLUTE_PATH.search(line) or WINDOWS_ABSOLUTE_PATH.search(line):
            findings.append((lineno, "machine-specific absolute path"))
        if PRIVATE_ENDPOINT.search(line):
            findings.append((lineno, "private-network endpoint"))
    return findings


def _is_binary(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            return b"\x00" in handle.read(BINARY_PROBE_BYTES)
    except OSError:
        return True


def scan_file(path: Path) -> list[tuple[int, str]]:
    if _is_binary(path):
        return []
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return []
    return scan_text(text)


def _tracked_files(root: Path) -> list[Path]:
    try:
        output = subprocess.run(
            ["git", "ls-files", "-z"],
            cwd=root,
            capture_output=True,
            check=True,
            timeout=60,
        ).stdout
    except (subprocess.SubprocessError, OSError):
        return sorted(p for p in root.rglob("*") if p.is_file() and ".git" not in p.parts)
    return [root / entry for entry in output.decode("utf-8", "surrogateescape").split("\0") if entry]


def load_allowlist(path: Path) -> set[tuple[str, str]]:
    """Return {(repo_relative_path, sha256)} for grandfathered files."""
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - yaml is a core dependency
        raise SystemExit(f"security lint: PyYAML unavailable: {exc}") from exc
    if not path.is_file():
        raise SystemExit(f"security lint: allowlist not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    entries = data.get("grandfathered", [])
    if not isinstance(entries, list):
        raise SystemExit("security lint: allowlist 'grandfathered' must be a list")
    allowed: set[tuple[str, str]] = set()
    for entry in entries:
        if not isinstance(entry, dict) or not {"path", "sha256", "reason", "provenance", "status"} <= set(entry):
            raise SystemExit(f"security lint: malformed allowlist entry: {entry!r}")
        if entry["status"] != "grandfathered":
            raise SystemExit(f"security lint: entry status must be 'grandfathered': {entry!r}")
        allowed.add((str(entry["path"]), str(entry["sha256"])))
    return allowed


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_security(root: Path, allowlist_path: Path | None = None) -> list[str]:
    """Scan tracked files under root; return human-readable findings."""
    allowlist_path = allowlist_path if allowlist_path is not None else root / DEFAULT_ALLOWLIST
    allowed = load_allowlist(allowlist_path)
    findings: list[str] = []
    for path in _tracked_files(root):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if (rel, _sha256(path)) in allowed:
            continue
        for lineno, rule in scan_file(path):
            findings.append(f"{rel}:{lineno}: {rule}")
    return findings


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    root = Path(args[args.index("--root") + 1]).resolve() if "--root" in args else Path.cwd().resolve()
    allowlist = root / DEFAULT_ALLOWLIST
    if "--allowlist" in args:
        allowlist = Path(args[args.index("--allowlist") + 1]).resolve()
    findings = check_security(root, allowlist)
    if findings:
        print("Security lint findings:")
        for finding in findings:
            print(f"  {finding}")
        return 1
    print("Security lint OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
