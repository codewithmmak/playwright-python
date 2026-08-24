"""Development CLI for linting, formatting, type-checking, and test execution.

Commands
--------
  lint           Run Ruff linter (add --fix to auto-correct)
  format         Run Ruff formatter (add --check to verify without writing)
  type-check     Run Mypy static analysis
  unit           Run unit tests with coverage report
  smoke          Run smoke suite — fast critical-path sanity check
  regression     Run full regression suite excluding slow tests
  local          Run complete test suite (local dev, single-process, verbose)
  report         Open the last HTML report in the default browser
  check-all      lint + format-check + type-check + unit (pre-commit gate)

All test commands write artifacts to artifacts/reports/, artifacts/logs/,
artifacts/screenshots/, and artifacts/traces/ as defined by ArtifactPaths.

Usage
-----
  python scripts/dev.py smoke
  python scripts/dev.py regression --workers 4
  python scripts/dev.py local --headed
  python scripts/dev.py report
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import webbrowser
from pathlib import Path

# ---------------------------------------------------------------------------
# Resolve repo root relative to this script so the CLI works regardless of
# the current working directory.
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent


def _python() -> str:
    """Return the virtualenv or current Python executable path."""
    venv_py = _REPO_ROOT / ".venv" / "Scripts" / "python.exe"
    if venv_py.exists():
        return str(venv_py)
    venv_py_nix = _REPO_ROOT / ".venv" / "bin" / "python"
    if venv_py_nix.exists():
        return str(venv_py_nix)
    return sys.executable


def _sanitize_cmd(cmd: list[str]) -> str:
    """Mask credentials and secrets in command-line arguments for safe terminal logging."""
    sanitized: list[str] = []
    for arg in cmd:
        masked = re.sub(
            r"((?:password|token|secret|api_key|key|pwd)\s*=\s*)([^\s]+)",
            r"\1[REDACTED]",
            arg,
            flags=re.IGNORECASE,
        )
        masked = re.sub(
            r"(Bearer\s+)[A-Za-z0-9_\-\.\+\/=]{8,}",
            r"\1[REDACTED]",
            masked,
            flags=re.IGNORECASE,
        )
        sanitized.append(masked)
    return " ".join(sanitized)


def _run(cmd: list[str], description: str, cwd: Path = _REPO_ROOT) -> int:
    """Run *cmd* in *cwd*, print structured feedback, and return the exit code."""
    print(f"\n>>> {description}")
    print(f"    {_sanitize_cmd(cmd)}\n")
    result = subprocess.run(cmd, cwd=str(cwd))
    label = "PASSED" if result.returncode == 0 else "FAILED"
    print(f"\n    {label}: {description} (exit {result.returncode})")
    return result.returncode


# ---------------------------------------------------------------------------
# Quality gates
# ---------------------------------------------------------------------------


def lint(fix: bool = False) -> int:
    cmd = [_python(), "-m", "ruff", "check", "."]
    if fix:
        cmd.append("--fix")
    return _run(cmd, f"Ruff linter{'  (auto-fix)' if fix else ''}")


def format_code(check: bool = False) -> int:
    cmd = [_python(), "-m", "ruff", "format", "."]
    if check:
        cmd.append("--check")
    return _run(cmd, f"Ruff formatter{'  (check only)' if check else ''}")


def type_check() -> int:
    return _run(
        [_python(), "-m", "mypy", "src", "tests"],
        "Mypy type checker",
    )


# ---------------------------------------------------------------------------
# Test run helpers — all sourced from ReportConfig so flags stay in sync.
# ---------------------------------------------------------------------------


def _pytest(mode: str, extra: list[str] | None = None) -> int:
    """Build argv from ReportConfig and run pytest."""
    # Import here so the CLI remains usable even if the framework src path
    # hasn't been added to PYTHONPATH yet (the subprocess inherits the env).
    sys.path.insert(0, str(_REPO_ROOT / "src"))
    from framework.core.reporting import ArtifactPaths, ReportConfig

    paths = ArtifactPaths(run_id=os.environ.get("QA_RUN_ID", ""))
    paths.ensure_dirs()

    cfg = ReportConfig(mode=mode, paths=paths, extra=extra or [])
    cmd = [_python(), "-m", "pytest"] + cfg.argv
    return _run(cmd, f"pytest  [{mode}]")


def unit() -> int:
    """Unit tests with coverage."""
    return _pytest("unit")


def smoke(workers: int = 0) -> int:
    """Smoke suite — fast critical-path sanity check."""
    extra: list[str] = []
    if workers:
        extra = ["-n", str(workers)]
    return _pytest("smoke", extra)


def regression(workers: int = 0) -> int:
    """Full regression suite excluding @pytest.mark.slow tests."""
    extra: list[str] = []
    if workers:
        extra = ["-n", str(workers)]
    return _pytest("regression", extra)


def local(headed: bool = False, record_video: bool = False) -> int:
    """Complete test suite — local developer run, single-process, verbose."""
    extra: list[str] = []
    if headed:
        extra.append("--headed")
    if record_video:
        extra.append("--record-video")
    return _pytest("local", extra)


def report() -> int:
    """Open the last HTML report in the default browser."""
    sys.path.insert(0, str(_REPO_ROOT / "src"))
    from framework.core.reporting import ArtifactPaths

    html = ArtifactPaths().html_report
    if not html.exists():
        print(f"No HTML report found at {html}")
        print("Run a test command first to generate it.")
        return 1
    print(f"Opening report: {html}")
    webbrowser.open(html.as_uri())
    return 0


def check_all() -> int:
    """Pre-commit gate: format-check → lint → type-check → unit tests."""
    codes = [
        format_code(check=True),
        lint(fix=False),
        type_check(),
        unit(),
    ]
    failed = sum(1 for c in codes if c != 0)
    if failed:
        print(f"\n{'='*60}")
        print(f"  check-all FAILED: {failed} step(s) did not pass.")
        print(f"{'='*60}")
        return 1
    print(f"\n{'='*60}")
    print("  check-all PASSED: all steps clean.")
    print(f"{'='*60}")
    return 0


def validate_ci() -> int:
    """Validate GitHub Actions and GitLab CI YAML files locally.

    Runs scripts/validate_ci.py which performs structural checks using
    PyYAML + yamllint (if available).  No external API calls are made.
    """
    script = _REPO_ROOT / "scripts" / "validate_ci.py"
    return _run([_python(), str(script)], "CI/CD YAML validation")


# ---------------------------------------------------------------------------
# CLI wiring
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dev",
        description="QA Framework development CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    # lint
    p = sub.add_parser("lint", help="Run Ruff linter")
    p.add_argument("--fix", action="store_true", help="Auto-fix lint violations")

    # format
    p = sub.add_parser("format", help="Run Ruff formatter")
    p.add_argument("--check", action="store_true", help="Check without writing files")

    # type-check
    sub.add_parser("type-check", help="Run Mypy static analysis")

    # unit
    sub.add_parser("unit", help="Unit tests with coverage")

    # smoke
    p = sub.add_parser("smoke", help="Smoke suite — fast critical-path sanity check")
    p.add_argument("-n", "--workers", type=int, default=0,
                   help="Parallel workers (0 = use ReportConfig default)")

    # regression
    p = sub.add_parser("regression", help="Full regression suite (excludes @slow)")
    p.add_argument("-n", "--workers", type=int, default=0,
                   help="Parallel workers (0 = use ReportConfig default)")

    # local
    p = sub.add_parser("local", help="Complete local dev run (single-process, verbose)")
    p.add_argument("--headed", action="store_true", help="Run browser in headed mode")
    p.add_argument("--record-video", action="store_true",
                   help="Record video for each test (saved to artifacts/videos/)")

    # report
    sub.add_parser("report", help="Open the last HTML report in the browser")

    # check-all
    sub.add_parser("check-all", help="Pre-commit gate: format + lint + type-check + unit")

    # validate-ci
    sub.add_parser("validate-ci", help="Validate GitHub Actions and GitLab CI YAML locally")

    return parser


def main() -> None:
    """CLI entrypoint registered as dev-cli in pyproject.toml."""
    parser = _build_parser()
    args = parser.parse_args()

    match args.command:
        case "lint":
            sys.exit(lint(fix=args.fix))
        case "format":
            sys.exit(format_code(check=args.check))
        case "type-check":
            sys.exit(type_check())
        case "unit":
            sys.exit(unit())
        case "smoke":
            sys.exit(smoke(workers=args.workers))
        case "regression":
            sys.exit(regression(workers=args.workers))
        case "local":
            sys.exit(local(headed=args.headed, record_video=args.record_video))
        case "report":
            sys.exit(report())
        case "check-all":
            sys.exit(check_all())
        case "validate-ci":
            sys.exit(validate_ci())
        case _:
            parser.print_help()
            sys.exit(1)


if __name__ == "__main__":
    main()
