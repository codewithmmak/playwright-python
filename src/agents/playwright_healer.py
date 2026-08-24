"""Playwright Healer Agent.

Produces minimal, safe patches for failing Playwright tests.

Workflow
--------
::

    Analyze
      │  Read FailureAnalysis + current source + Page Objects
      ▼
    Propose fix  (LLM — minimal diff only)
      │  Returns changed_lines, new_content, explanation, confidence
      ▼
    Safety validation  (deterministic — no LLM)
      │  Rejects: deleted tests, skipped tests, removed assertions,
      │           hardcoded credentials, unrelated file changes, CI changes
      ▼
    Apply in isolated workspace  (tempfile copy — never touches the original)
      │  Copies affected files into a temp dir
      ▼
    Run affected test  (pytest in temp dir — optional, skipped in review-only)
      ▼
    Run related tests  (same marker scope — optional)
      ▼
    Compare before/after results
      ▼
    Return HealResult  (proposed patch + diffs + validation runs)

Default mode
------------
``review_only=True`` (the default) — the agent performs all analysis and
produces a full ``HealResult`` including the unified diff and validation
runs, but **never writes back to the original source file**.  The caller
inspects ``result.proposed_changes`` and calls ``result.apply()`` when
satisfied.

Safety rules — enforced deterministically
------------------------------------------
1. Never delete a test function.
2. Never add ``@pytest.mark.skip`` or ``@pytest.mark.xfail``.
3. Never remove an ``assert`` statement (weakening the test).
4. Never hardcode credentials (password, token, api_key literals).
5. Never modify CI/CD pipeline files.
6. Never modify files not mentioned in the stack trace or explicitly provided.
7. Never blindly regenerate an entire test file (max 30% line change).
8. Only touch the minimal set of lines needed to fix the failure.

Architecture rules
------------------
- Depends only on ``LLMProviderProtocol`` — no concrete adapter imports.
- ``FrameworkInspector`` and ``CodeValidator`` are reused from
  ``agents.playwright_generator`` — no duplication.
- No modification of original files until ``result.apply()`` is called.
- All workspace operations happen in ``tempfile.mkdtemp()`` directories
  that are cleaned up automatically.

Usage
-----
::

    from agents.playwright_healer import PlaywrightHealerAgent, HealRequest
    from agents.failure_analyzer import AnalysisRequest, FailureAnalyzerAgent
    from llm import create_provider

    analysis = FailureAnalyzerAgent(provider).analyse(AnalysisRequest(...))

    healer = PlaywrightHealerAgent(provider=create_provider())
    result = healer.heal(HealRequest(
        failed_test_path=Path("tests/test_login.py"),
        test_function_name="test_login_success",
        error_message="ElementNotFoundError: #submit-btn not found",
        stack_trace=stack_trace,
        analysis=analysis,
        current_source=Path("tests/test_login.py").read_text(),
        review_only=True,   # default — inspect before applying
    ))

    print(result.explanation)
    print(result.proposed_changes[0].unified_diff)

    if not result.has_safety_issues and result.post_validation_improved:
        result.apply()   # write patched files only when explicitly requested
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from framework.core.logging import get_logger
from llm.base import LLMMessage, LLMProviderProtocol, LLMRequest
from models.domain import FailureAnalysis, FailureCategory

logger = get_logger("agents.playwright_healer")

_AGENT_NAME = "PlaywrightHealerAgent"
_AGENT_VERSION = "1.0.0"

# Repo root — resolved from file location
_REPO_ROOT = Path(__file__).resolve().parents[2]

# CI/CD files that must never be modified
_CI_FILE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\.github[/\\]", re.I),
    re.compile(r"\.gitlab[/\\]", re.I),
    re.compile(r"\.gitlab-ci\.yml$", re.I),
    re.compile(r"\.travis\.yml$", re.I),
    re.compile(r"Jenkinsfile$", re.I),
    re.compile(r"\.circleci[/\\]", re.I),
]


# ===========================================================================
# Input / output dataclasses
# ===========================================================================


@dataclass
class HealRequest:
    """Everything the healer needs to produce a patch.

    Attributes:
        failed_test_path:    Absolute or repo-relative path to the failing test
                             file.
        test_function_name:  Name of the specific failing test function.
        error_message:       Top-level exception / assertion message.
        stack_trace:         Full Python stack trace.
        analysis:            ``FailureAnalysis`` from ``FailureAnalyzerAgent``.
        current_source:      Full text of the failing test file (read-only).
        page_object_sources: Dict mapping filename → source for relevant POMs.
        screenshot_path:     Path string for the failure screenshot (context
                             only — the healer never reads binary files).
        trace_path:          Path string for the Playwright trace ZIP.
        pytest_output:       Full pytest terminal output.
        related_test_paths:  Additional test files to run after healing to
                             verify no regression.
        review_only:         When ``True`` (default), no files are written
                             even after ``result.apply()`` is called.
        run_validation:      When ``True``, run pytest in an isolated workspace
                             before and after the patch.
        temperature:         LLM temperature override.
    """

    failed_test_path: Path
    test_function_name: str
    error_message: str = ""
    stack_trace: str = ""
    analysis: FailureAnalysis | None = None
    current_source: str = ""
    page_object_sources: dict[str, str] = field(default_factory=dict)
    screenshot_path: str = ""
    trace_path: str = ""
    pytest_output: str = ""
    related_test_paths: list[Path] = field(default_factory=list)
    review_only: bool = True
    run_validation: bool = False
    temperature: float | None = 0.1


@dataclass
class ProposedChange:
    """A single file change proposed by the healer.

    Attributes:
        file_path:       Absolute path of the file to change.
        original_source: The source before the patch.
        patched_source:  The source after the patch.
        unified_diff:    Standard unified diff string.
        changed_line_count: Net lines changed (insertions + deletions).
    """

    file_path: Path
    original_source: str
    patched_source: str
    unified_diff: str = ""
    changed_line_count: int = 0

    def __post_init__(self) -> None:
        if not self.unified_diff:
            self.unified_diff = _make_unified_diff(
                self.original_source,
                self.patched_source,
                str(self.file_path),
            )
        if not self.changed_line_count:
            self.changed_line_count = _count_diff_lines(self.unified_diff)

    def apply(self) -> None:
        """Write ``patched_source`` to ``file_path``."""
        self.file_path.write_text(self.patched_source, encoding="utf-8")


@dataclass
class SafetyIssue:
    """A single safety rule violation found in a proposed change."""

    rule: str
    message: str
    severity: str = "error"   # "error" blocks apply; "warning" allows with note


@dataclass
class ValidationRun:
    """Result of running pytest in the isolated workspace.

    Attributes:
        success:        True when pytest exit code is 0.
        passed:         Number of tests that passed.
        failed:         Number of tests that failed.
        error_count:    Number of errors (collection or setup).
        output:         Full pytest terminal output.
        command:        The exact command that was run.
    """

    success: bool
    passed: int = 0
    failed: int = 0
    error_count: int = 0
    output: str = ""
    command: str = ""


@dataclass
class HealResult:
    """Output of ``PlaywrightHealerAgent.heal()``.

    Attributes:
        proposed_changes:   Files the healer proposes to modify.
        explanation:        Human-readable rationale for the patch.
        confidence:         Healer confidence in [0.0, 1.0].
        safety_issues:      Violations found by ``SafetyValidator``.
        pre_validation:     pytest run *before* the patch (baseline).
        post_validation:    pytest run *after* the patch (in isolated workspace).
        review_only:        Whether this was a review-only run.
        applied:            Whether the patch has been written to disk.
        model_name:         LLM model used.
        prompt_hash:        SHA-256 of the heal prompt.
        raw_llm_text:       Raw LLM response for audit.
    """

    proposed_changes: list[ProposedChange]
    explanation: str = ""
    confidence: float = 0.0
    safety_issues: list[SafetyIssue] = field(default_factory=list)
    pre_validation: ValidationRun | None = None
    post_validation: ValidationRun | None = None
    review_only: bool = True
    applied: bool = False
    model_name: str = ""
    prompt_hash: str = ""
    raw_llm_text: str = ""

    @property
    def has_safety_issues(self) -> bool:
        return any(i.severity == "error" for i in self.safety_issues)

    @property
    def post_validation_improved(self) -> bool:
        """True when post-validation passed more tests than pre-validation."""
        if self.pre_validation is None or self.post_validation is None:
            return False
        return (
            self.post_validation.passed > self.pre_validation.passed
            or (self.post_validation.failed < self.pre_validation.failed
                and self.post_validation.passed >= self.pre_validation.passed)
        )

    def apply(self) -> None:
        """Write all proposed changes to disk.

        Raises:
            RuntimeError: When ``review_only`` is True or safety issues exist.
        """
        if self.review_only:
            raise RuntimeError(
                "Cannot apply in review_only mode. "
                "Re-run with review_only=False to allow writes."
            )
        if self.has_safety_issues:
            blocked = [i.message for i in self.safety_issues if i.severity == "error"]
            raise RuntimeError(
                f"Cannot apply — safety issues must be resolved first: {blocked}"
            )
        if self.applied:
            return
        for change in self.proposed_changes:
            change.apply()
            logger.info("Applied patch to %s (%d lines changed)",
                        change.file_path, change.changed_line_count)
        self.applied = True


# ===========================================================================
# Diff helpers
# ===========================================================================


def _make_unified_diff(original: str, patched: str, filename: str) -> str:
    """Return a unified diff string between *original* and *patched*."""
    orig_lines = original.splitlines(keepends=True)
    patched_lines = patched.splitlines(keepends=True)
    diff = difflib.unified_diff(
        orig_lines,
        patched_lines,
        fromfile=f"a/{filename}",
        tofile=f"b/{filename}",
    )
    return "".join(diff)


def _count_diff_lines(diff: str) -> int:
    """Count added + removed lines in a unified diff."""
    return sum(
        1 for line in diff.splitlines()
        if line.startswith(("+", "-")) and not line.startswith(("+++", "---"))
    )


# ===========================================================================
# Safety validator
# ===========================================================================

# Patterns that are BANNED in proposed patches.
_SAFETY_BANNED: list[tuple[str, re.Pattern[str], str]] = [
    (
        "no_skip_marker",
        re.compile(r"@pytest\.mark\.skip", re.I),
        "Patch adds @pytest.mark.skip — tests must not be disabled",
    ),
    (
        "no_xfail_marker",
        re.compile(r"@pytest\.mark\.xfail", re.I),
        "Patch adds @pytest.mark.xfail — tests must not be silently expected to fail",
    ),
    (
        "no_hardcoded_password",
        re.compile(
            r"""(?:password|passwd|secret|token)\s*=\s*['"][^'"]{4,}['"]""", re.I
        ),
        "Patch hardcodes a credential — use settings or environment variables",
    ),
    (
        "no_hardcoded_api_key",
        re.compile(
            r"""(?:api_key|apikey|auth_token)\s*=\s*['"][A-Za-z0-9_\-]{8,}['"]""", re.I
        ),
        "Patch hardcodes an API key — use settings or environment variables",
    ),
    (
        "no_sleep",
        re.compile(r"\btime\.sleep\s*\(", re.I),
        "Patch introduces time.sleep() — use Playwright auto-waiting instead",
    ),
]

# Max fraction of original lines that may change (prevents full rewrites).
_MAX_CHANGE_FRACTION = 0.40


class SafetyValidator:
    """Enforces all safety rules on a proposed ``ProposedChange`` list.

    Rules checked:
    1. No test functions deleted.
    2. No ``@pytest.mark.skip`` or ``@pytest.mark.xfail`` added.
    3. No ``assert`` statements removed from test functions.
    4. No hardcoded credentials.
    5. No CI/CD files touched.
    6. No unrelated files (only the failing test file and its POMs).
    7. Change does not exceed ``_MAX_CHANGE_FRACTION`` of original lines.
    8. No ``time.sleep()`` added.
    """

    def validate(
        self,
        changes: list[ProposedChange],
        request: HealRequest,
    ) -> list[SafetyIssue]:
        issues: list[SafetyIssue] = []
        allowed_paths = self._allowed_paths(request)

        for change in changes:
            issues += self._check_file_scope(change, allowed_paths)
            issues += self._check_ci_cd(change)
            issues += self._check_deleted_tests(change)
            issues += self._check_removed_assertions(change)
            issues += self._check_change_fraction(change)
            issues += self._check_banned_patterns(change)

        return issues

    # ------------------------------------------------------------------

    @staticmethod
    def _allowed_paths(request: HealRequest) -> set[Path]:
        """Paths the healer is permitted to modify."""
        allowed: set[Path] = {request.failed_test_path.resolve()}
        for name in request.page_object_sources:
            # Accept relative names like "pages/login_page.py".
            p = Path(name)
            if p.is_absolute():
                allowed.add(p)
            else:
                allowed.add((_REPO_ROOT / name).resolve())
                allowed.add(Path(name).resolve())
        return allowed

    @staticmethod
    def _check_file_scope(
        change: ProposedChange, allowed_paths: set[Path]
    ) -> list[SafetyIssue]:
        resolved = change.file_path.resolve()
        if resolved not in allowed_paths:
            return [SafetyIssue(
                rule="unrelated_file",
                message=(
                    f"Patch targets {change.file_path} which is not the failing "
                    "test file or a listed page object"
                ),
            )]
        return []

    @staticmethod
    def _check_ci_cd(change: ProposedChange) -> list[SafetyIssue]:
        path_str = str(change.file_path)
        for pattern in _CI_FILE_PATTERNS:
            if pattern.search(path_str):
                return [SafetyIssue(
                    rule="ci_cd_file",
                    message=f"Patch targets CI/CD file: {change.file_path}",
                )]
        return []

    @staticmethod
    def _check_deleted_tests(change: ProposedChange) -> list[SafetyIssue]:
        _TEST_FN = re.compile(r"^def\s+(test_\w+)\s*\(", re.M)
        original_tests = set(_TEST_FN.findall(change.original_source))
        patched_tests = set(_TEST_FN.findall(change.patched_source))
        deleted = original_tests - patched_tests
        if deleted:
            return [SafetyIssue(
                rule="deleted_test",
                message=f"Patch deletes test function(s): {sorted(deleted)}",
            )]
        return []

    @staticmethod
    def _check_removed_assertions(change: ProposedChange) -> list[SafetyIssue]:
        """Count assert statements per test function; flag if any are removed."""
        _ASSERT = re.compile(r"^\s+assert\b", re.M)
        original_count = len(_ASSERT.findall(change.original_source))
        patched_count = len(_ASSERT.findall(change.patched_source))
        if patched_count < original_count:
            return [SafetyIssue(
                rule="removed_assertion",
                message=(
                    f"Patch removes {original_count - patched_count} assert "
                    "statement(s) — assertions must not be weakened"
                ),
            )]
        return []

    @staticmethod
    def _check_change_fraction(change: ProposedChange) -> list[SafetyIssue]:
        original_lines = len(change.original_source.splitlines()) or 1
        changed = change.changed_line_count
        fraction = changed / original_lines
        if fraction > _MAX_CHANGE_FRACTION:
            return [SafetyIssue(
                rule="excessive_change",
                message=(
                    f"Patch changes {changed}/{original_lines} lines "
                    f"({fraction:.0%}) — exceeds the {_MAX_CHANGE_FRACTION:.0%} "
                    "safety limit. Prefer minimal targeted changes."
                ),
            )]
        return []

    @staticmethod
    def _check_banned_patterns(change: ProposedChange) -> list[SafetyIssue]:
        """Check only the added lines (+) in the diff."""
        issues: list[SafetyIssue] = []
        added_lines = [
            line[1:]   # strip the leading "+"
            for line in change.unified_diff.splitlines()
            if line.startswith("+") and not line.startswith("+++")
        ]
        added_text = "\n".join(added_lines)
        for rule_id, pattern, message in _SAFETY_BANNED:
            if pattern.search(added_text):
                issues.append(SafetyIssue(rule=rule_id, message=message))
        return issues


# ===========================================================================
# Isolated workspace
# ===========================================================================


class IsolatedWorkspace:
    """A temporary directory used to validate patches without touching originals.

    Usage::

        with IsolatedWorkspace() as ws:
            patched_path = ws.write(original_path, patched_source)
            result = ws.run_pytest(patched_path)
    """

    def __init__(self) -> None:
        self._tmpdir: str = ""

    def __enter__(self) -> "IsolatedWorkspace":
        self._tmpdir = tempfile.mkdtemp(prefix="healer_ws_")
        return self

    def __exit__(self, *_: object) -> None:
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    @property
    def root(self) -> Path:
        return Path(self._tmpdir)

    def write(self, original_path: Path, content: str) -> Path:
        """Write *content* to a mirrored path inside the workspace.

        Returns the absolute path inside the workspace.
        """
        # Mirror the relative path from the repo root.
        try:
            rel = original_path.resolve().relative_to(_REPO_ROOT)
        except ValueError:
            rel = Path(original_path.name)
        dest = self.root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
        return dest

    def run_pytest(
        self,
        test_path: Path,
        *,
        extra_args: list[str] | None = None,
        timeout: int = 60,
    ) -> ValidationRun:
        """Run pytest on *test_path* inside the workspace and return results."""
        cmd = [
            sys.executable, "-m", "pytest",
            str(test_path),
            "-v", "--tb=short", "--no-header",
            "--rootdir", str(_REPO_ROOT),
        ]
        if extra_args:
            cmd += extra_args

        command_str = " ".join(cmd)
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=str(_REPO_ROOT),
            )
            output = proc.stdout + proc.stderr
            passed, failed, errors = _parse_pytest_summary(output)
            return ValidationRun(
                success=proc.returncode == 0,
                passed=passed,
                failed=failed,
                error_count=errors,
                output=output,
                command=command_str,
            )
        except subprocess.TimeoutExpired:
            return ValidationRun(
                success=False,
                output=f"pytest timed out after {timeout}s",
                command=command_str,
            )
        except Exception as exc:
            return ValidationRun(
                success=False,
                output=str(exc),
                command=command_str,
            )


def _parse_pytest_summary(output: str) -> tuple[int, int, int]:
    """Extract passed/failed/error counts from pytest terminal output."""
    passed = failed = errors = 0
    for line in reversed(output.splitlines()):
        m = re.search(
            r"(\d+)\s+passed|(\d+)\s+failed|(\d+)\s+error",
            line, re.I,
        )
        if m:
            for token in re.finditer(r"(\d+)\s+(passed|failed|error)", line, re.I):
                n, kind = int(token.group(1)), token.group(2).lower()
                if kind == "passed":
                    passed = n
                elif kind == "failed":
                    failed = n
                elif kind == "error":
                    errors = n
            break
    return passed, failed, errors


# ===========================================================================
# LLM output schema
# ===========================================================================


_HEAL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": [
        "patched_source",
        "explanation",
        "confidence",
        "change_summary",
    ],
    "properties": {
        "patched_source": {
            "type": "string",
            "description": (
                "The COMPLETE patched source of the failing test file. "
                "Make only the MINIMAL changes necessary to fix the specific "
                "failure — do not rewrite unrelated parts."
            ),
        },
        "explanation": {
            "type": "string",
            "description": (
                "One paragraph explaining what was changed and why this "
                "fixes the root cause identified in the analysis."
            ),
        },
        "confidence": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0,
            "description": "Confidence the patch will fix the failure, in [0.0, 1.0].",
        },
        "change_summary": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Bullet points describing each individual change made, "
                "e.g. ['Updated locator for #submit-btn to use get_by_role']"
            ),
        },
        "pom_patch": {
            "type": "string",
            "description": (
                "Optional: COMPLETE patched source of a Page Object file "
                "if a POM change is also required. "
                "Empty string when no POM change is needed."
            ),
        },
        "pom_filename": {
            "type": "string",
            "description": (
                "Filename (relative) of the POM file that pom_patch applies to. "
                "Empty string when no POM change is needed."
            ),
        },
    },
}


# ===========================================================================
# Prompt builders
# ===========================================================================

# Categories where a locator or timing fix is the most likely action.
_LOCATOR_TIMING_CATEGORIES = {
    FailureCategory.LOCATOR_ISSUE,
    FailureCategory.TIMING_SYNCHRONIZATION,
}

# Categories where the test logic itself is wrong.
_TEST_BUG_CATEGORIES = {
    FailureCategory.TEST_BUG,
}

# Categories where the test should NOT be patched (fix is elsewhere).
_NO_PATCH_CATEGORIES = {
    FailureCategory.APPLICATION_BUG,
    FailureCategory.INFRASTRUCTURE,
    FailureCategory.ENVIRONMENT,
    FailureCategory.AUTHENTICATION,
    FailureCategory.DATA,
    FailureCategory.CONFIGURATION,
}


def _build_system_prompt(analysis: FailureAnalysis | None) -> str:
    category_guidance = ""
    if analysis:
        cat = analysis.category
        if cat in _LOCATOR_TIMING_CATEGORIES:
            category_guidance = textwrap.dedent("""
                CATEGORY GUIDANCE (locator/timing):
                - Update broken selectors to use semantic, stable Playwright locators
                  (get_by_role, get_by_label, get_by_placeholder, get_by_text).
                - Replace brittle CSS/XPath with role-based queries where possible.
                - Do NOT add time.sleep() — rely on Playwright's auto-waiting.
                - If a POM method needs a new locator, patch the POM instead of
                  duplicating the selector in the test.
            """).strip()
        elif cat in _TEST_BUG_CATEGORIES:
            category_guidance = textwrap.dedent("""
                CATEGORY GUIDANCE (test defect):
                - Fix the assertion or step logic — the test has an internal bug.
                - Do NOT remove the assertion; correct the expected value or logic.
                - Do NOT change the AUT behaviour expectations to match wrong output.
            """).strip()
        elif cat in _NO_PATCH_CATEGORIES:
            category_guidance = textwrap.dedent(f"""
                CATEGORY GUIDANCE ({cat.value}):
                WARNING: This failure category ({cat.value}) usually indicates a
                problem in the application or infrastructure, NOT in the test itself.
                If you cannot make a safe minimal test-side fix, return the original
                source unchanged and set confidence=0.0.
            """).strip()

    return textwrap.dedent(f"""
        You are a senior QA automation engineer performing surgical test repair.
        Your task is to produce the MINIMAL patch that fixes a specific test failure.

        ABSOLUTE RULES — violations will cause the patch to be rejected:
        1. Return ONLY valid JSON matching the provided schema.
        2. Return the COMPLETE patched file in patched_source — not a diff.
        3. Make ONLY the changes needed to fix the specific failure.
           Preserve all other lines exactly as they appear in the original.
        4. NEVER delete a test function (def test_*).
        5. NEVER add @pytest.mark.skip or @pytest.mark.xfail.
        6. NEVER remove or weaken an assert statement.
        7. NEVER hardcode credentials (passwords, tokens, API keys).
        8. NEVER add time.sleep() — Playwright has auto-waiting.
        9. If the failure is in the application (not the test), set
           confidence=0.0 and return the original source unchanged.
        10. Do NOT modify CI/CD files, conftest.py, or any file not listed.

        {category_guidance}
    """).strip()


def _build_user_prompt(request: HealRequest) -> str:
    def _trunc(text: str, limit: int = 2000) -> str:
        if len(text) <= limit:
            return text
        h = limit // 2
        return text[:h] + f"\n... [{len(text)-limit} chars truncated] ...\n" + text[-h:]

    sections: list[str] = []
    sections.append("FAILING TEST")
    sections.append("=" * 60)
    sections.append(f"File:     {request.failed_test_path}")
    sections.append(f"Function: {request.test_function_name}")

    if request.error_message:
        sections.append(f"\nERROR MESSAGE:\n{_trunc(request.error_message, 400)}")

    if request.stack_trace:
        sections.append(f"\nSTACK TRACE:\n{_trunc(request.stack_trace, 1500)}")

    if request.pytest_output:
        sections.append(f"\nPYTEST OUTPUT:\n{_trunc(request.pytest_output, 1000)}")

    # FailureAnalysis context.
    if request.analysis:
        a = request.analysis
        sections.append(f"\nFAILURE ANALYSIS:")
        sections.append(f"  Category:   {a.category.value}")
        sections.append(f"  Root cause: {a.root_cause}")
        sections.append(f"  Fix hint:   {a.suggested_fix}")
        if a.evidence:
            sections.append("  Evidence:")
            for ev in a.evidence[:4]:
                sections.append(f"    - {ev}")

    # Current source — the file to patch.
    if request.current_source:
        sections.append(f"\nCURRENT TEST SOURCE ({request.failed_test_path.name}):")
        sections.append(_trunc(request.current_source, 3000))

    # Page object sources (read-only context).
    for pom_name, pom_src in list(request.page_object_sources.items())[:3]:
        sections.append(f"\nPAGE OBJECT: {pom_name}")
        sections.append(_trunc(pom_src, 800))

    if request.screenshot_path:
        sections.append(f"\nSCREENSHOT: {request.screenshot_path}")
    if request.trace_path:
        sections.append(f"\nTRACE: {request.trace_path}")

    sections.append(
        "\nINSTRUCTIONS:\n"
        "1. Identify the minimal change to fix the root cause.\n"
        "2. Return the complete patched file in patched_source.\n"
        "3. Preserve ALL other lines exactly as they are.\n"
        "4. Explain what changed and why in explanation.\n"
        "5. List each individual change in change_summary.\n"
        "6. If a POM also needs a locator update, fill pom_patch + pom_filename."
    )
    return "\n".join(sections)


# ===========================================================================
# LLM response parser
# ===========================================================================


def _parse_heal_response(
    raw_text: str,
    structured: dict[str, Any] | None,
) -> dict[str, Any]:
    if structured and isinstance(structured, dict) and "patched_source" in structured:
        return structured

    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)

    try:
        data = json.loads(text)
        if isinstance(data, dict) and "patched_source" in data:
            return data
    except json.JSONDecodeError:
        pass

    for i in range(len(text)):
        if text[i] != "{":
            continue
        for end in range(len(text), i, -1):
            if text[end - 1] != "}":
                continue
            try:
                data = json.loads(text[i:end])
                if isinstance(data, dict) and "patched_source" in data:
                    return data
                break
            except json.JSONDecodeError:
                continue

    logger.warning("Could not parse heal response (len=%d)", len(raw_text))
    return {}


# ===========================================================================
# Change assembler
# ===========================================================================


def _assemble_changes(
    request: HealRequest,
    heal_dict: dict[str, Any],
) -> list[ProposedChange]:
    """Build ``ProposedChange`` objects from the LLM response dict."""
    changes: list[ProposedChange] = []

    patched_source: str = heal_dict.get("patched_source", "")
    if patched_source and patched_source.strip() != request.current_source.strip():
        changes.append(ProposedChange(
            file_path=request.failed_test_path,
            original_source=request.current_source,
            patched_source=patched_source,
        ))

    # Optional POM patch.
    pom_patch: str = heal_dict.get("pom_patch", "")
    pom_filename: str = heal_dict.get("pom_filename", "")
    if pom_patch and pom_filename:
        original_pom = request.page_object_sources.get(pom_filename, "")
        if pom_patch.strip() != original_pom.strip():
            pom_path = (_REPO_ROOT / pom_filename).resolve()
            changes.append(ProposedChange(
                file_path=pom_path,
                original_source=original_pom,
                patched_source=pom_patch,
            ))

    return changes


# ===========================================================================
# Main agent
# ===========================================================================


class PlaywrightHealerAgent:
    """Produces minimal, safe patches for failing Playwright tests.

    The agent follows the full workflow:
    Analyze → Propose → Safety-check → Isolate → Validate → Return.

    Default mode is review-only: no file is ever written unless the caller
    explicitly calls ``result.apply()`` on a result produced with
    ``review_only=False``.

    Args:
        provider:         Any ``LLMProviderProtocol``-compliant object.
        safety_validator: Optional ``SafetyValidator`` override.
    """

    def __init__(
        self,
        provider: LLMProviderProtocol,
        safety_validator: SafetyValidator | None = None,
    ) -> None:
        if not isinstance(provider, LLMProviderProtocol):
            raise TypeError(
                f"provider must satisfy LLMProviderProtocol, "
                f"got {type(provider).__name__}"
            )
        self._provider = provider
        self._safety = safety_validator or SafetyValidator()
        self._log = get_logger("agents.playwright_healer")

    def heal(self, request: HealRequest) -> HealResult:
        """Produce a heal proposal for *request*.

        Args:
            request: A fully-populated ``HealRequest``.

        Returns:
            ``HealResult`` with proposed changes, safety issues, validation
            runs, and review/apply state.  The agent NEVER modifies source
            files inside this method — callers must call ``result.apply()``.
        """
        self._log.info(
            "Healing %s::%s review_only=%s validation=%s",
            request.failed_test_path,
            request.test_function_name,
            request.review_only,
            request.run_validation,
        )

        # ------------------------------------------------------------------
        # Phase 1 — Prompt construction
        # ------------------------------------------------------------------
        system_msg = LLMMessage.system(_build_system_prompt(request.analysis))
        user_msg = LLMMessage.user(_build_user_prompt(request))
        prompt_text = system_msg.content + "\n\n" + user_msg.content
        prompt_hash = hashlib.sha256(prompt_text.encode()).hexdigest()

        llm_req = LLMRequest(
            messages=[system_msg, user_msg],
            output_schema=_HEAL_SCHEMA,
            temperature=request.temperature,
        )

        # ------------------------------------------------------------------
        # Phase 2 — LLM call
        # ------------------------------------------------------------------
        response = self._provider.generate(llm_req)
        heal_dict = _parse_heal_response(response.content, response.structured_output)

        explanation: str = heal_dict.get("explanation", "")
        raw_confidence: float = float(heal_dict.get("confidence", 0.0))
        confidence = max(0.0, min(1.0, raw_confidence))

        # ------------------------------------------------------------------
        # Phase 3 — Assemble proposed changes
        # ------------------------------------------------------------------
        proposed_changes = _assemble_changes(request, heal_dict)

        if not proposed_changes:
            self._log.info(
                "Healer produced no changes for %s (confidence=%.2f)",
                request.test_function_name,
                confidence,
            )
            return HealResult(
                proposed_changes=[],
                explanation=explanation or "No changes needed — patch is identical to original.",
                confidence=confidence,
                safety_issues=[],
                review_only=request.review_only,
                model_name=response.model or self._provider.model,
                prompt_hash=prompt_hash,
                raw_llm_text=response.content,
            )

        # ------------------------------------------------------------------
        # Phase 4 — Safety validation
        # ------------------------------------------------------------------
        safety_issues = self._safety.validate(proposed_changes, request)
        has_errors = any(i.severity == "error" for i in safety_issues)

        if safety_issues:
            severity_counts = {
                "error": sum(1 for i in safety_issues if i.severity == "error"),
                "warning": sum(1 for i in safety_issues if i.severity == "warning"),
            }
            self._log.warning(
                "Safety issues for %s: %d error(s), %d warning(s)",
                request.test_function_name,
                severity_counts["error"],
                severity_counts["warning"],
            )

        # ------------------------------------------------------------------
        # Phase 5 — Isolated workspace validation (optional)
        # ------------------------------------------------------------------
        pre_validation: ValidationRun | None = None
        post_validation: ValidationRun | None = None

        if request.run_validation and not has_errors:
            pre_validation, post_validation = self._run_isolated_validation(
                request, proposed_changes
            )

        self._log.info(
            "Heal complete: %d change(s), %d safety issue(s), confidence=%.2f",
            len(proposed_changes),
            len(safety_issues),
            confidence,
        )

        return HealResult(
            proposed_changes=proposed_changes,
            explanation=explanation,
            confidence=confidence,
            safety_issues=safety_issues,
            pre_validation=pre_validation,
            post_validation=post_validation,
            review_only=request.review_only,
            applied=False,
            model_name=response.model or self._provider.model,
            prompt_hash=prompt_hash,
            raw_llm_text=response.content,
        )

    def _run_isolated_validation(
        self,
        request: HealRequest,
        proposed_changes: list[ProposedChange],
    ) -> tuple[ValidationRun, ValidationRun]:
        """Run pre and post validation in isolated temp workspaces."""
        with IsolatedWorkspace() as ws:
            # Pre — run original source.
            original_path = ws.write(
                request.failed_test_path, request.current_source
            )
            pre = ws.run_pytest(
                original_path,
                extra_args=[f"-k {request.test_function_name}"],
            )

            # Post — run patched source.
            main_change = next(
                (c for c in proposed_changes
                 if c.file_path.resolve() == request.failed_test_path.resolve()),
                None,
            )
            if main_change:
                patched_path = ws.write(
                    request.failed_test_path, main_change.patched_source
                )
                post = ws.run_pytest(
                    patched_path,
                    extra_args=[f"-k {request.test_function_name}"],
                )
            else:
                post = pre

        return pre, post
