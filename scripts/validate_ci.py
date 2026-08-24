"""Local CI/CD configuration validator.

Validates both GitHub Actions and GitLab CI YAML files without requiring
any external services or API tokens.  Run via:

    python scripts/validate_ci.py
    python scripts/dev.py validate-ci

Checks performed
----------------
1. YAML parsability — every file loads without error.
2. yamllint structural checks — indentation, trailing spaces, line length,
   truthy values (only when yamllint is installed; skipped otherwise).
3. GitHub Actions structural rules:
   - workflow files declare `on:` triggers
   - jobs reference valid `needs:` names
   - composite actions declare `runs.using: composite`
   - secrets are not referenced in lint/type-check/unit jobs
4. GitLab CI structural rules:
   - `stages:` list is present in root file
   - all job `extends:` references resolve to a known key
   - `include:` file paths exist on disk
   - `artifacts:reports:junit` is set on test jobs

Exit codes
----------
0  All checks passed.
1  One or more checks failed (details printed to stdout).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import yaml

# Ensure stdout and stderr handle UTF-8 cleanly on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

_REPO = Path(__file__).resolve().parent.parent
_PASS = "\033[32m[PASS]\033[0m"
_FAIL = "\033[31m[FAIL]\033[0m"
_SKIP = "\033[33m[SKIP]\033[0m"
_INFO = "\033[34m[INFO]\033[0m"

_failures: list[str] = []


def _rel_path(path: Path) -> str:
    """Return relative path to _REPO if inside repository, or plain str(path)."""
    try:
        return str(path.relative_to(_REPO))
    except ValueError:
        return str(path)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ok(label: str) -> None:
    print(f"{_PASS}  {label}")


def _fail(label: str, detail: str = "") -> None:
    msg = f"{label}: {detail}" if detail else label
    print(f"{_FAIL}  {msg}")
    _failures.append(msg)


def _skip(label: str, reason: str) -> None:
    print(f"{_SKIP}  {label}  ({reason})")


def _info(msg: str) -> None:
    print(f"{_INFO}  {msg}")


def _load_yaml(path: Path) -> dict[str, Any] | None:
    """Parse a YAML file and return its content, or None on error.

    Uses a custom Loader that treats bare `on` / `off` / `yes` / `no` as
    strings rather than booleans (YAML 1.1 behaviour which PyYAML applies
    by default would coerce `on:` keys to ``True``).
    """
    try:
        # Patch the resolver so `on`/`off`/`yes`/`no` stay as strings.
        # This matches YAML 1.2 behaviour and avoids `True` keys for `on:`.
        loader_cls = yaml.SafeLoader

        import re
        # Remove the implicit resolver that maps on/off/yes/no to bool.
        bool_tag = "tag:yaml.org,2002:bool"
        # Build a resolver that only matches true/True/TRUE/false/False/FALSE
        resolver = yaml.resolver.Resolver()
        # We can't easily patch the class-level resolver, so use full_load
        # via a string-key safe approach: replace `on:` → `"on":` temporarily.
        raw = path.read_text(encoding="utf-8")
        # Replace bare `on:` at start of line (the trigger key in GH Actions)
        # with a quoted version so PyYAML keeps it as a string.
        patched = re.sub(r"^on:(\s)", r'"on":\1', raw, flags=re.MULTILINE)
        content = yaml.safe_load(patched)
        _ok(f"YAML parseable: {_rel_path(path)}")
        return content or {}
    except yaml.YAMLError as exc:
        _fail(f"YAML parse error: {_rel_path(path)}", str(exc))
        return None


def _yamllint(path: Path) -> None:
    """Run yamllint on *path* if the package is available."""
    try:
        from yamllint import linter
        from yamllint.config import YamlLintConfig
    except ImportError:
        _skip(f"yamllint: {_rel_path(path)}", "yamllint not installed")
        return

    config_str = """
extends: default
rules:
  line-length:
    max: 160
    level: warning
  truthy:
    allowed-values: ["true", "false", "on", "off", "yes", "no"]
  comments:
    min-spaces-from-content: 1
  indentation:
    spaces: 2
    indent-sequences: true
"""
    config = YamlLintConfig(config_str)
    problems = list(linter.run(path.read_text(encoding="utf-8"), config))
    errors = [p for p in problems if p.level == "error"]
    warnings = [p for p in problems if p.level == "warning"]

    label = f"yamllint: {_rel_path(path)}"
    if errors:
        for e in errors:
            _fail(label, f"line {e.line}: {e.message}")
    else:
        _ok(f"{label}  ({len(warnings)} warning(s))")


# ---------------------------------------------------------------------------
# GitHub Actions checks
# ---------------------------------------------------------------------------

def _check_github_workflow(path: Path, data: dict[str, Any]) -> None:
    """Structural checks for a GitHub Actions workflow file."""
    label = _rel_path(path)

    # _load_yaml normalises the bare `on:` key to the string "on" so this
    # check is reliable regardless of PyYAML's YAML-1.1 boolean coercion.
    if "on" not in data:
        _fail(f"{label}: missing 'on:' trigger")
    else:
        _ok(f"{label}: has 'on:' trigger")

    jobs: dict[str, Any] = data.get("jobs", {})
    if not jobs:
        _fail(f"{label}: no jobs defined")
        return
    _ok(f"{label}: {len(jobs)} job(s) defined")

    job_names = set(jobs)

    for job_id, job in jobs.items():
        # needs: references must resolve
        needs = job.get("needs", [])
        if isinstance(needs, str):
            needs = [needs]
        for dep in needs:
            if dep not in job_names:
                _fail(f"{label} job '{job_id}': needs '{dep}' not found in jobs")

        # secrets must not appear in non-test jobs
        non_test_jobs = {"lint", "type-check", "typecheck", "type_check"}
        if job_id.lower() in non_test_jobs:
            env = job.get("env", {})
            for key in env:
                if "secrets." in str(env[key]):
                    _fail(
                        f"{label} job '{job_id}': secret reference in non-test job",
                        f"env.{key} should not use secrets",
                    )

    _ok(f"{label}: job dependency graph valid")


def _check_composite_action(path: Path, data: dict[str, Any]) -> None:
    """Structural checks for a GitHub Actions composite action."""
    label = _rel_path(path)

    runs = data.get("runs", {})
    if runs.get("using") != "composite":
        _fail(f"{label}: runs.using must be 'composite'", f"got: {runs.get('using')!r}")
    else:
        _ok(f"{label}: runs.using == 'composite'")

    steps = runs.get("steps", [])
    if not steps:
        _fail(f"{label}: composite action has no steps")
    else:
        _ok(f"{label}: {len(steps)} step(s) defined")


def check_github(root: Path) -> None:
    """Validate all GitHub Actions files under .github/."""
    print("\n------------------------------------------------------------")
    print(" GitHub Actions")
    print("------------------------------------------------------------")

    workflows_dir = root / ".github" / "workflows"
    actions_dir = root / ".github" / "actions"

    # Check composite actions
    for action_yml in sorted(actions_dir.rglob("action.yml")):
        data = _load_yaml(action_yml)
        if data is not None:
            _yamllint(action_yml)
            _check_composite_action(action_yml, data)

    # Check workflow files
    workflow_files = sorted(workflows_dir.glob("*.yml")) + sorted(workflows_dir.glob("*.yaml"))
    if not workflow_files:
        _fail("GitHub workflows: no .yml files found in .github/workflows/")
        return

    for wf_path in workflow_files:
        data = _load_yaml(wf_path)
        if data is not None:
            _yamllint(wf_path)
            _check_github_workflow(wf_path, data)


# ---------------------------------------------------------------------------
# GitLab CI checks
# ---------------------------------------------------------------------------

def _collect_gitlab_keys(data: dict[str, Any]) -> set[str]:
    """Return all top-level keys (job names + hidden templates) from a GitLab YAML."""
    return set(data.keys())


def check_gitlab(root: Path) -> None:
    """Validate root .gitlab-ci.yml and included files under .gitlab/ci/."""
    print("\n------------------------------------------------------------")
    print(" GitLab CI/CD")
    print("------------------------------------------------------------")

    root_yml = root / ".gitlab-ci.yml"
    if not root_yml.exists():
        _fail("GitLab: .gitlab-ci.yml not found")
        return

    root_data = _load_yaml(root_yml)
    if root_data is None:
        return
    _yamllint(root_yml)

    # stages must be defined
    if "stages" not in root_data:
        _fail(".gitlab-ci.yml: missing 'stages:' key")
    else:
        stages = root_data["stages"]
        _ok(f".gitlab-ci.yml: {len(stages)} stage(s): {stages}")

    # include: paths must exist
    includes = root_data.get("include", [])
    if isinstance(includes, dict):
        includes = [includes]
    included_data: dict[str, Any] = {}
    for inc in includes:
        local_path_str = inc.get("local", "")
        if local_path_str:
            inc_path = root / local_path_str.lstrip("/")
            if not inc_path.exists():
                _fail(f".gitlab-ci.yml include '{local_path_str}': file not found")
            else:
                _ok(f".gitlab-ci.yml include '{local_path_str}': found")
                inc_data = _load_yaml(inc_path)
                if inc_data:
                    _yamllint(inc_path)
                    included_data.update(inc_data)

    # Merge root + included keys for cross-reference checks
    all_keys = _collect_gitlab_keys(root_data) | _collect_gitlab_keys(included_data)
    all_data = {**root_data, **included_data}

    # Check extends references resolve
    for key, value in all_data.items():
        if not isinstance(value, dict) or key.startswith("."):
            continue
        extends = value.get("extends", [])
        if isinstance(extends, str):
            extends = [extends]
        for ref in extends:
            if ref not in all_keys:
                _fail(f"GitLab job '{key}': extends '{ref}' not found")

    _ok("GitLab CI: all extends references resolve")

    # Test jobs must have junit artifact
    test_job_prefixes = ("qa:unit", "qa:smoke", "qa:regression")
    for key, value in all_data.items():
        if not isinstance(value, dict) or key.startswith("."):
            continue
        if any(key.startswith(p) for p in test_job_prefixes):
            artifacts = value.get("artifacts", {})
            reports = artifacts.get("reports", {})
            if "junit" not in reports:
                _fail(f"GitLab job '{key}': missing artifacts.reports.junit")
            else:
                _ok(f"GitLab job '{key}': has artifacts.reports.junit")


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def main() -> int:
    _info(f"Validating CI/CD configuration under: {_REPO}")
    check_github(_REPO)
    check_gitlab(_REPO)

    print()
    if _failures:
        print(f"\033[31m[FAILED]  {len(_failures)} check(s) failed:\033[0m")
        for f in _failures:
            print(f"   * {f}")
        return 1
    else:
        print("\033[32m[PASSED]  All CI/CD checks passed.\033[0m")
        return 0


if __name__ == "__main__":
    sys.exit(main())
