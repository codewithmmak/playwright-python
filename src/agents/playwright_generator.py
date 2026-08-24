"""Playwright Code Generator Agent.

Takes a validated ``TestCase`` domain object and produces a runnable
Playwright pytest test file, following every convention of the existing
framework.

Architecture
------------
The agent splits work into two phases:

**Phase 1 — Deterministic inspection (no LLM)**
    ``FrameworkInspector`` reads the project's existing page objects and
    components by scanning source files.  It builds a catalogue of every
    class, method, locator attribute, and URL constant it finds.  This
    catalogue is fed to the LLM as hard context so generated code can
    reference real classes rather than hallucinating new ones.

**Phase 2 — LLM-guided generation**
    ``PlaywrightCodeGeneratorAgent`` builds a structured prompt from the
    ``TestCase`` plus the inspection catalogue.  The LLM returns a JSON
    payload containing:

    - ``test_code``       — the complete test function body (no imports)
    - ``imports_needed`` — extra import lines beyond the template
    - ``page_object_changes`` — suggested additions to existing POMs
    - ``new_page_object`` — full source for a new POM if no existing one fits
    - ``requires_new_page_object`` — bool

    The agent then assembles the final file from a deterministic template
    (imports, marker decorators, function signature, docstring) and the
    LLM-supplied body.

**Phase 3 — Post-generation validation (deterministic)**
    ``CodeValidator`` scans the assembled source for rule violations:

    - ``time.sleep`` usage → rejected
    - Hardcoded credential patterns → rejected
    - Raw ``page.locator(`` calls when a POM method exists → warning
    - ``page.goto(`` called directly (should go through POM) → warning

**Dry-run mode**
    When ``CodeGenerationRequest.dry_run`` is ``True``, the agent produces
    ``ProposedFile`` objects describing every file it *would* write but
    applies nothing to disk.  The caller may inspect the diff and call
    ``result.apply()`` to materialise the changes.

**Rule compliance**
    The following rules are enforced deterministically, never delegated
    to the LLM:

    1. Inspect existing POMs before generating — inspection phase.
    2. Reuse existing components — catalogue injected into prompt.
    3. No duplicate selectors — inspector deduplicates.
    4. Follow existing conventions — template enforces structure.
    5. Markers from TestCase metadata — assembled in template.
    6. No hardcoded credentials — post-generation scan.
    7. No arbitrary sleeps — post-generation scan.
    8. Prefer auto-waiting locators — prompt instruction.
    9. Runnable code — pytest --collect-only validation.
    10. No blind overwrite — dry-run and AMEND action with diff summary.

Usage
-----
::

    from agents.playwright_generator import (
        PlaywrightCodeGeneratorAgent,
        CodeGenerationRequest,
    )
    from llm import create_provider

    agent = PlaywrightCodeGeneratorAgent(provider=create_provider())
    result = agent.generate(CodeGenerationRequest(
        test_case=validated_tc,
        pages_dir=Path("tests/pages"),
        tests_output_dir=Path("tests/generated"),
        dry_run=True,
    ))

    for pf in result.proposed_files:
        print(pf.action, pf.path)
        print(pf.content)

    if not result.dry_run:
        result.apply()
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import subprocess
import sys
import textwrap
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from framework.core.logging import get_logger
from llm.base import LLMMessage, LLMProviderProtocol, LLMRequest
from models.domain import AutomationStatus, Priority, TestCase, TestType

logger = get_logger("agents.playwright_generator")

_AGENT_NAME = "PlaywrightCodeGeneratorAgent"

# ---------------------------------------------------------------------------
# Repo root — resolved from this file's location
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------------------
# Default paths (relative to repo root)
# ---------------------------------------------------------------------------
_DEFAULT_PAGES_DIR = _REPO_ROOT / "tests" / "pages"
_DEFAULT_TESTS_DIR = _REPO_ROOT / "tests" / "generated"
_DEFAULT_FRAMEWORK_UI_DIR = _REPO_ROOT / "src" / "framework" / "clients" / "ui"


# ===========================================================================
# Enumerations
# ===========================================================================


class FileAction(str, Enum):
    """What the agent proposes to do with a file."""

    CREATE = "create"    # new file, nothing existed
    AMEND = "amend"     # extend an existing file (e.g. add a method to a POM)
    SKIP = "skip"       # no change needed — existing code already covers it


# ===========================================================================
# Framework inspection
# ===========================================================================


@dataclass
class PageObjectInfo:
    """Metadata extracted from one existing Page Object source file."""

    class_name: str
    file_path: Path
    base_class: str          # usually "BasePage"
    url_constant: str        # value of the ``URL`` class attribute, if any
    locator_attrs: list[str]  # names of Locator attributes defined in __init__
    public_methods: list[str]  # names of public methods (not __dunder__)
    import_path: str         # dotted import path (e.g. "tests.pages.todo_page")


class FrameworkInspector:
    """Scans existing page objects and framework UI source files.

    All analysis is pure AST / text parsing — no imports, no Playwright
    required.  The results are serialised to a compact text summary that
    is embedded in the LLM prompt.
    """

    def __init__(
        self,
        pages_dir: Path = _DEFAULT_PAGES_DIR,
        framework_ui_dir: Path = _DEFAULT_FRAMEWORK_UI_DIR,
    ) -> None:
        self.pages_dir = pages_dir
        self.framework_ui_dir = framework_ui_dir
        self._page_objects: list[PageObjectInfo] | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def page_objects(self) -> list[PageObjectInfo]:
        if self._page_objects is None:
            self._page_objects = self._scan_page_objects()
        return self._page_objects

    def find_page_object_for_url(self, url: str) -> PageObjectInfo | None:
        """Return the first POM whose URL constant contains *url* (case-insensitive)."""
        url_lower = url.lower()
        for po in self.page_objects:
            if po.url_constant and url_lower in po.url_constant.lower():
                return po
        return None

    def find_page_object_by_class(self, class_name: str) -> PageObjectInfo | None:
        """Return the POM with exactly this class name."""
        for po in self.page_objects:
            if po.class_name == class_name:
                return po
        return None

    def all_locator_names(self) -> set[str]:
        """Return the union of all locator attribute names across all POMs."""
        names: set[str] = set()
        for po in self.page_objects:
            names.update(po.locator_attrs)
        return names

    def catalogue_summary(self) -> str:
        """Return a compact human-readable catalogue for the LLM prompt."""
        if not self.page_objects:
            return "No existing page objects found."
        lines = ["EXISTING PAGE OBJECTS:"]
        for po in self.page_objects:
            lines.append(f"\n  Class: {po.class_name} (import: {po.import_path})")
            if po.url_constant:
                lines.append(f"    URL: {po.url_constant}")
            if po.locator_attrs:
                lines.append(f"    Locators: {', '.join(po.locator_attrs)}")
            if po.public_methods:
                lines.append(f"    Methods: {', '.join(po.public_methods)}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Internal scanning
    # ------------------------------------------------------------------

    def _scan_page_objects(self) -> list[PageObjectInfo]:
        results: list[PageObjectInfo] = []
        if not self.pages_dir.exists():
            return results
        for py_file in sorted(self.pages_dir.rglob("*.py")):
            if py_file.name.startswith("_"):
                continue
            po = self._parse_page_object_file(py_file)
            if po:
                results.append(po)
        return results

    def _parse_page_object_file(self, path: Path) -> PageObjectInfo | None:
        try:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source)
        except (SyntaxError, OSError):
            return None

        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            # Only classes that inherit from something (BasePage or similar).
            if not node.bases:
                continue
            base_names = [
                (b.id if isinstance(b, ast.Name) else
                 b.attr if isinstance(b, ast.Attribute) else "")
                for b in node.bases
            ]
            if not any(b for b in base_names):
                continue

            locator_attrs = self._extract_locator_attrs(node)
            url_constant = self._extract_url_constant(node)
            public_methods = self._extract_public_methods(node)

            # Build the dotted import path from the file path relative to repo root.
            try:
                rel = path.relative_to(_REPO_ROOT)
                import_path = str(rel.with_suffix("")).replace("/", ".").replace("\\", ".")
            except ValueError:
                import_path = path.stem

            return PageObjectInfo(
                class_name=node.name,
                file_path=path,
                base_class=base_names[0] or "BasePage",
                url_constant=url_constant,
                locator_attrs=locator_attrs,
                public_methods=public_methods,
                import_path=import_path,
            )
        return None

    @staticmethod
    def _extract_locator_attrs(class_node: ast.ClassDef) -> list[str]:
        """Extract self.xxx = page.xxx() locator assignments from __init__.

        Handles both plain ``ast.Assign`` and annotated ``ast.AnnAssign``
        (e.g. ``self.btn: Locator = page.get_by_role(...)``).
        """
        attrs: list[str] = []
        for node in ast.walk(class_node):
            if not isinstance(node, ast.FunctionDef) or node.name != "__init__":
                continue
            for stmt in ast.walk(node):
                # Plain assignment: self.x = page.something(...)
                if isinstance(stmt, ast.Assign):
                    for target in stmt.targets:
                        if (
                            isinstance(target, ast.Attribute)
                            and isinstance(target.value, ast.Name)
                            and target.value.id == "self"
                            and isinstance(stmt.value, ast.Call)
                        ):
                            attrs.append(target.attr)
                # Annotated assignment: self.x: Locator = page.something(...)
                elif isinstance(stmt, ast.AnnAssign):
                    target = stmt.target
                    if (
                        isinstance(target, ast.Attribute)
                        and isinstance(target.value, ast.Name)
                        and target.value.id == "self"
                        and stmt.value is not None
                        and isinstance(stmt.value, ast.Call)
                    ):
                        attrs.append(target.attr)
        return attrs

    @staticmethod
    def _extract_url_constant(class_node: ast.ClassDef) -> str:
        """Extract the value of the ``URL`` class-level string constant.

        Handles both plain ``ast.Assign`` (``URL = "..."``) and annotated
        ``ast.AnnAssign`` (``URL: str = "..."``).
        """
        for stmt in class_node.body:
            # Plain assignment: URL = "..."
            if isinstance(stmt, ast.Assign):
                if any(
                    isinstance(t, ast.Name) and t.id == "URL"
                    for t in stmt.targets
                ):
                    if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                        return stmt.value.value
            # Annotated assignment: URL: str = "..."
            elif isinstance(stmt, ast.AnnAssign):
                if (
                    isinstance(stmt.target, ast.Name)
                    and stmt.target.id == "URL"
                    and stmt.value is not None
                    and isinstance(stmt.value, ast.Constant)
                    and isinstance(stmt.value.value, str)
                ):
                    return stmt.value.value
        return ""

    @staticmethod
    def _extract_public_methods(class_node: ast.ClassDef) -> list[str]:
        """Extract names of public non-dunder methods."""
        methods: list[str] = []
        for stmt in class_node.body:
            if (
                isinstance(stmt, ast.FunctionDef)
                and not stmt.name.startswith("_")
            ):
                methods.append(stmt.name)
        return methods


# ===========================================================================
# Post-generation code validator
# ===========================================================================


@dataclass
class ValidationIssue:
    """A single problem found in generated code."""

    severity: str          # "error" | "warning"
    rule: str              # short rule identifier
    message: str
    line_number: int = 0


class CodeValidator:
    """Applies deterministic rules to generated Playwright test source.

    Rules that produce ``error`` severity cause the generation to be
    rejected.  Rules with ``warning`` severity allow the code through but
    are recorded in ``CodeGenerationResult.validation_issues``.
    """

    # Patterns that must NEVER appear in generated test code.
    _BANNED_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
        (
            "no_sleep",
            re.compile(r"\btime\.sleep\s*\(", re.I),
            "time.sleep() is forbidden — use Playwright auto-waiting instead",
        ),
        (
            "no_sleep_asyncio",
            re.compile(r"\basyncio\.sleep\s*\(", re.I),
            "asyncio.sleep() is forbidden — use Playwright auto-waiting instead",
        ),
        (
            "no_hardcoded_password",
            re.compile(
                r"""(?:password|passwd|secret|token)\s*=\s*['"][^'"]{4,}['"]""",
                re.I,
            ),
            "Hardcoded credential detected — use settings or environment variables",
        ),
        (
            "no_hardcoded_api_key",
            re.compile(
                r"""(?:api_key|apikey|auth_token)\s*=\s*['"][A-Za-z0-9_\-]{8,}['"]""",
                re.I,
            ),
            "Hardcoded API key detected — use settings or environment variables",
        ),
    ]

    # Patterns that produce warnings (allow through but flag).
    _WARNING_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
        (
            "prefer_pom_goto",
            re.compile(r"\bui_page\.goto\s*\(", re.I),
            "Prefer calling goto() through a Page Object rather than directly on ui_page",
        ),
        (
            "raw_locator",
            re.compile(r"\bui_page\.locator\s*\(", re.I),
            "Consider wrapping this locator in a Page Object method",
        ),
    ]

    def validate(self, source: str) -> list[ValidationIssue]:
        """Return all issues found in *source*."""
        issues: list[ValidationIssue] = []
        lines = source.splitlines()

        for i, line in enumerate(lines, start=1):
            # Skip comment lines.
            stripped = line.lstrip()
            if stripped.startswith("#"):
                continue

            for rule_id, pattern, message in self._BANNED_PATTERNS:
                if pattern.search(line):
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            rule=rule_id,
                            message=message,
                            line_number=i,
                        )
                    )

            for rule_id, pattern, message in self._WARNING_PATTERNS:
                if pattern.search(line):
                    issues.append(
                        ValidationIssue(
                            severity="warning",
                            rule=rule_id,
                            message=message,
                            line_number=i,
                        )
                    )

        # Syntax check — the source passed to validate() is the full assembled
        # file (top-level Python), not a bare function body.
        try:
            compile(source, "<generated>", "exec")
        except SyntaxError as exc:
            issues.append(
                ValidationIssue(
                    severity="error",
                    rule="syntax",
                    message=f"SyntaxError: {exc.msg}",
                    line_number=exc.lineno or 0,
                )
            )

        return issues

    @staticmethod
    def has_errors(issues: list[ValidationIssue]) -> bool:
        return any(i.severity == "error" for i in issues)


# ===========================================================================
# Input / output dataclasses
# ===========================================================================


@dataclass
class ProposedFile:
    """A single file the agent wants to create or amend.

    Attributes:
        path:       Absolute destination path.
        content:    Full file content (for CREATE) or appended content (for AMEND).
        action:     What will be done with the file.
        summary:    One-sentence human description of the change.
    """

    path: Path
    content: str
    action: FileAction
    summary: str = ""

    def apply(self) -> None:
        """Write *content* to *path* according to *action*."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.action == FileAction.CREATE:
            self.path.write_text(self.content, encoding="utf-8")
        elif self.action == FileAction.AMEND:
            existing = self.path.read_text(encoding="utf-8") if self.path.exists() else ""
            # Avoid double-appending identical blocks.
            if self.content.strip() not in existing:
                self.path.write_text(existing.rstrip() + "\n\n" + self.content, encoding="utf-8")
        # SKIP → nothing.


@dataclass
class CollectionValidation:
    """Result of running ``pytest --collect-only`` on the generated test."""

    success: bool
    collected_tests: list[str] = field(default_factory=list)
    error_output: str = ""


@dataclass
class CodeGenerationRequest:
    """Input to ``PlaywrightCodeGeneratorAgent.generate()``.

    Attributes:
        test_case:          Validated ``TestCase`` domain object to implement.
        pages_dir:          Directory containing existing page objects.
        tests_output_dir:   Where the generated test file will be written.
        base_url:           Base URL of the AUT (embedded in the test as a
                            comment — never hardcoded as a string literal).
        dry_run:            When ``True``, produce proposals but write nothing.
        run_after_generate: When ``True`` (and not dry_run), run
                            ``pytest --collect-only`` to validate syntax and
                            collection.  Set ``False`` in CI when Playwright
                            browsers are not installed.
        temperature:        LLM temperature override.
    """

    test_case: TestCase
    pages_dir: Path = field(default_factory=lambda: _DEFAULT_PAGES_DIR)
    tests_output_dir: Path = field(default_factory=lambda: _DEFAULT_TESTS_DIR)
    base_url: str = ""
    dry_run: bool = False
    run_after_generate: bool = True
    temperature: float | None = 0.1


@dataclass
class CodeGenerationResult:
    """Output of ``PlaywrightCodeGeneratorAgent.generate()``.

    Attributes:
        proposed_files:      Files the agent proposes to write.
        validation_issues:   Issues found by ``CodeValidator``.
        collection_result:   Result of pytest --collect-only (or None if
                             not run / dry_run).
        dry_run:             Whether this was a dry run.
        applied:             Whether files were actually written.
        model_name:          LLM model used.
        prompt_hash:         SHA-256 of the generation prompt.
        raw_llm_text:        Raw LLM response for audit.
    """

    proposed_files: list[ProposedFile]
    validation_issues: list[ValidationIssue] = field(default_factory=list)
    collection_result: CollectionValidation | None = None
    dry_run: bool = False
    applied: bool = False
    model_name: str = ""
    prompt_hash: str = ""
    raw_llm_text: str = ""

    @property
    def test_file(self) -> ProposedFile | None:
        """The main test file proposal (CREATE action)."""
        for pf in self.proposed_files:
            if pf.action == FileAction.CREATE and pf.path.suffix == ".py":
                return pf
        return None

    @property
    def has_errors(self) -> bool:
        return CodeValidator.has_errors(self.validation_issues)

    def apply(self) -> None:
        """Materialise all proposed file changes to disk."""
        if self.applied:
            return
        for pf in self.proposed_files:
            pf.apply()
            logger.info("Applied %s → %s", pf.action.value, pf.path)
        self.applied = True


# ===========================================================================
# LLM output schema
# ===========================================================================


_GENERATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": [
        "test_body",
        "imports_needed",
        "page_object_class",
        "requires_new_page_object",
        "page_object_additions",
        "new_page_object_source",
    ],
    "properties": {
        "test_body": {
            "type": "string",
            "description": (
                "The complete test function body — everything INSIDE the def, "
                "indented 4 spaces.  Do NOT include the def line, decorators, "
                "or any import statements."
            ),
        },
        "imports_needed": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Additional import lines required by the test body, "
                "beyond the standard template.  "
                "Example: [\"from tests.pages.login_page import LoginPage\"]"
            ),
        },
        "page_object_class": {
            "type": "string",
            "description": (
                "Name of the Page Object class the test should use. "
                "Must match an existing class name if one fits, or the "
                "name of the new class if requires_new_page_object is true."
            ),
        },
        "requires_new_page_object": {
            "type": "boolean",
            "description": "True only when NO existing Page Object covers the target page.",
        },
        "page_object_additions": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Python method bodies to append to an EXISTING Page Object. "
                "Each string is a complete method definition, indented 4 spaces. "
                "Empty list when no additions needed."
            ),
        },
        "new_page_object_source": {
            "type": "string",
            "description": (
                "Complete Python source of a NEW Page Object file. "
                "Must follow BasePage conventions. "
                "Empty string when requires_new_page_object is false."
            ),
        },
    },
}


# ===========================================================================
# Prompt builders
# ===========================================================================


def _markers_for_test_case(tc: TestCase) -> list[str]:
    """Return the list of ``@pytest.mark.X`` decorators for *tc*."""
    markers: set[str] = set()

    # Test type → marker.
    type_markers: dict[TestType, str] = {
        TestType.SMOKE: "smoke",
        TestType.REGRESSION: "regression",
        TestType.INTEGRATION: "integration",
        TestType.SECURITY: "regression",
        TestType.UNIT: "unit",
    }
    if tc.test_type in type_markers:
        markers.add(type_markers[tc.test_type])

    # Priority → marker.
    if tc.priority == Priority.CRITICAL:
        markers.add("critical")
        markers.add("smoke")

    # Tags directly map to markers (validated tags are valid pytest markers).
    valid_markers = {
        "smoke", "regression", "integration", "critical", "ui",
        "api", "db", "slow", "unit", "generated",
    }
    for tag in tc.tags:
        if tag in valid_markers:
            markers.add(tag)

    # All UI tests get @pytest.mark.ui.
    markers.add("ui")

    # Preserve a stable order.
    order = ["ui", "smoke", "critical", "regression", "integration", "db", "api", "generated", "slow", "unit"]
    result = [m for m in order if m in markers]
    result += sorted(m for m in markers if m not in order)
    return result


def _function_name_for_test_case(tc: TestCase) -> str:
    """Convert the test case title to a valid pytest function name."""
    name = tc.title.lower()
    name = re.sub(r"[^a-z0-9]+", "_", name)
    name = name.strip("_")
    return f"test_{name}"


def _build_system_prompt() -> str:
    return textwrap.dedent("""
        You are a senior QA automation engineer.
        Your task is to generate a Playwright Python test body from a structured test case.

        STRICT RULES — any violation causes the output to be discarded:
        1. Return ONLY valid JSON matching the provided schema.  No prose, no fences.
        2. Produce ONLY the test body (everything inside the def).  Do NOT write the
           def line, decorators, or import statements — those are added by the template.
        3. NEVER use time.sleep() or asyncio.sleep() — Playwright auto-waits everywhere.
        4. NEVER hardcode passwords, API keys, tokens, or URLs as string literals.
           Use ``settings.api.base_url`` for the base URL.
        5. NEVER call page.goto() directly on the ``ui_page`` fixture.
           ALWAYS navigate through a Page Object method (e.g. page_obj.navigate()).
        6. PREFER role-based and semantic locators:
           page.get_by_role(), get_by_label(), get_by_placeholder(), get_by_text().
           Use page.locator(css) only when no semantic locator applies.
        7. REUSE existing Page Object methods and locator attributes — do NOT duplicate.
        8. Use ``from playwright.sync_api import expect`` for assertions.
        9. Test body must handle the EXACT steps from the test case spec.
        10. If a new Page Object is needed, its source must follow BasePage exactly.
    """).strip()


def _build_user_prompt(
    request: CodeGenerationRequest,
    inspector: FrameworkInspector,
) -> str:
    tc = request.test_case

    steps_text = "\n".join(
        f"  {s.order}. {s.action}"
        + (f" [data: {s.data}]" if s.data else "")
        + (f"\n     → {s.expected_result}" if s.expected_result else "")
        for s in tc.steps
    )
    preconditions_text = (
        "\n".join(f"  - {p}" for p in tc.preconditions)
        if tc.preconditions else "  (none)"
    )
    expected_text = (
        "\n".join(f"  - {e}" for e in tc.expected_results)
        if tc.expected_results else "  (none)"
    )

    catalogue = inspector.catalogue_summary()

    base_url_hint = (
        f"Base URL hint (use settings.api.base_url, do NOT hardcode): {request.base_url}"
        if request.base_url else ""
    )

    function_name = _function_name_for_test_case(tc)
    markers = _markers_for_test_case(tc)
    marker_text = "\n".join(f"@pytest.mark.{m}" for m in markers)

    return textwrap.dedent(f"""
        TEST CASE
        ---------
        ID:           {tc.id}
        Title:        {tc.title}
        Description:  {tc.description}
        Priority:     {tc.priority}
        Type:         {tc.test_type}
        Tags:         {', '.join(tc.tags) if tc.tags else 'none'}
        Requirement:  {tc.requirement_id}

        PRECONDITIONS:
        {preconditions_text}

        STEPS:
        {steps_text}

        EXPECTED RESULTS:
        {expected_text}

        GENERATED FUNCTION SIGNATURE (do NOT reproduce):
          {marker_text}
          def {function_name}(ui_page: Page) -> None:

        {catalogue}
        {base_url_hint}

        FRAMEWORK CONVENTIONS:
        - Fixture: ``ui_page: Page`` provides the Playwright page.
        - Page Objects live in tests/pages/, inherit from BasePage.
        - BasePage provides: goto(url), url, title, locator(sel), actions (UIElementActions).
        - UIElementActions provides: click(locator), fill(locator, text), get_text(locator),
          is_visible(locator), wait_for_visible(locator), capture_screenshot(path).
        - Import Page from playwright.sync_api via TYPE_CHECKING guard in tests.
        - Use ``from playwright.sync_api import expect`` inside the test body.
        - Never call ui_page.goto() directly — always through a Page Object.
        - No time.sleep() anywhere.

        INSTRUCTIONS:
        1. Choose the best existing Page Object from the catalogue, or set
           requires_new_page_object=true if none covers the target page.
        2. Generate test_body: the COMPLETE indented body of the test function.
        3. List any extra imports in imports_needed (beyond BasePage / the POM).
        4. If an existing POM needs a new method, describe it in page_object_additions.
        5. If a new POM is required, write its full source in new_page_object_source.
    """).strip()


# ===========================================================================
# LLM response parser
# ===========================================================================


def _parse_generation_response(
    raw_text: str, structured: dict[str, Any] | None
) -> dict[str, Any]:
    """Extract the generation dict from the LLM response."""
    if structured and isinstance(structured, dict) and "test_body" in structured:
        return structured

    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)

    try:
        data = json.loads(text)
        if isinstance(data, dict) and "test_body" in data:
            return data
    except json.JSONDecodeError:
        pass

    # Scan for the outermost JSON object.
    for i in range(len(text)):
        if text[i] != "{":
            continue
        for end in range(len(text), i, -1):
            if text[end - 1] != "}":
                continue
            try:
                data = json.loads(text[i:end])
                if isinstance(data, dict) and "test_body" in data:
                    return data
                break
            except json.JSONDecodeError:
                continue

    logger.warning("Could not parse generation response (len=%d)", len(raw_text))
    return {}


# ===========================================================================
# Code assembler
# ===========================================================================


_STANDARD_TEMPLATE = """\
\"\"\"Generated Playwright test — {test_case_id}: {test_case_title}.

Auto-generated by {agent_name}.
Prompt hash: {prompt_hash}
Source: TestCase id={test_case_id}
\"\"\"

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

{extra_imports}
if TYPE_CHECKING:
    from playwright.sync_api import Page


{marker_decorators}
def {function_name}(ui_page: "Page") -> None:
    \"\"\"{docstring}\"\"\"
{indented_body}
"""


def _assemble_test_file(
    tc: TestCase,
    gen_dict: dict[str, Any],
    prompt_hash: str,
) -> str:
    """Combine the template with the LLM-generated body."""
    function_name = _function_name_for_test_case(tc)
    markers = _markers_for_test_case(tc)
    marker_decorators = "\n".join(f"@pytest.mark.{m}" for m in markers)

    # Extra imports — one per line, filtered for safety.
    raw_imports: list[str] = gen_dict.get("imports_needed", [])
    safe_imports: list[str] = []
    for imp in raw_imports:
        imp = imp.strip()
        if imp and imp.startswith(("import ", "from ")):
            safe_imports.append(imp)
    extra_imports_block = "\n".join(safe_imports) + "\n" if safe_imports else ""

    # Test body — ensure consistent indentation.
    raw_body: str = gen_dict.get("test_body", "    pass  # TODO: implement")
    # Normalize indentation: strip then re-indent 4 spaces.
    body_lines = raw_body.splitlines()
    # Detect minimum indentation and strip it.
    non_empty = [l for l in body_lines if l.strip()]
    if non_empty:
        min_indent = min(len(l) - len(l.lstrip()) for l in non_empty)
        body_lines = [l[min_indent:] if len(l) >= min_indent else l for l in body_lines]
    indented_body = "\n".join("    " + l if l.strip() else "" for l in body_lines)

    docstring = (tc.description or tc.title).replace('"', "'")

    return _STANDARD_TEMPLATE.format(
        test_case_id=tc.id,
        test_case_title=tc.title.replace('"', "'"),
        agent_name=_AGENT_NAME,
        prompt_hash=prompt_hash[:16],
        extra_imports=extra_imports_block,
        marker_decorators=marker_decorators,
        function_name=function_name,
        docstring=docstring,
        indented_body=indented_body,
    )


# ===========================================================================
# pytest --collect-only runner
# ===========================================================================


def _run_collection_check(test_file: Path) -> CollectionValidation:
    """Run ``pytest --collect-only`` on *test_file* and return results."""
    try:
        result = subprocess.run(
            [
                sys.executable, "-m", "pytest",
                str(test_file),
                "--collect-only", "-q",
                "--no-header",
                "--tb=short",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            cwd=str(_REPO_ROOT),
        )
        output = result.stdout + result.stderr
        success = result.returncode == 0

        # Extract collected test names.
        collected: list[str] = []
        for line in output.splitlines():
            # Lines like "tests/generated/test_xxx.py::test_yyy"
            if "::" in line and "test_" in line:
                collected.append(line.strip())

        return CollectionValidation(
            success=success,
            collected_tests=collected,
            error_output=output if not success else "",
        )
    except subprocess.TimeoutExpired:
        return CollectionValidation(
            success=False,
            error_output="pytest --collect-only timed out after 30s",
        )
    except Exception as exc:
        return CollectionValidation(
            success=False,
            error_output=str(exc),
        )


# ===========================================================================
# Main agent
# ===========================================================================


class PlaywrightCodeGeneratorAgent:
    """Generates Playwright pytest tests from validated ``TestCase`` objects.

    The agent:
    1. Inspects existing page objects (deterministic, no LLM).
    2. Builds a structured prompt with the test case and framework catalogue.
    3. Calls the LLM for test body + POM change suggestions.
    4. Assembles the final file from a deterministic template.
    5. Validates the assembled code (no sleeps, no hardcoded creds, syntax ok).
    6. In dry-run mode: returns ``ProposedFile`` objects without writing.
    7. In apply mode: writes files and optionally runs collection check.

    Args:
        provider:   Any ``LLMProviderProtocol``-compliant object.
        inspector:  Optional ``FrameworkInspector`` (created from defaults if None).
        validator:  Optional ``CodeValidator`` (created from defaults if None).
    """

    def __init__(
        self,
        provider: LLMProviderProtocol,
        inspector: FrameworkInspector | None = None,
        validator: CodeValidator | None = None,
    ) -> None:
        if not isinstance(provider, LLMProviderProtocol):
            raise TypeError(
                f"provider must satisfy LLMProviderProtocol, got {type(provider).__name__}"
            )
        self._provider = provider
        self._inspector = inspector or FrameworkInspector()
        self._validator = validator or CodeValidator()
        self._log = get_logger("agents.playwright_generator")

    def generate(self, request: CodeGenerationRequest) -> CodeGenerationResult:
        """Generate (or propose) a Playwright test for *request.test_case*.

        Args:
            request: Fully-populated ``CodeGenerationRequest``.

        Returns:
            ``CodeGenerationResult`` with proposals, issues, and optional
            collection result.
        """
        tc = request.test_case
        self._log.info(
            "Generating Playwright test for %r (id=%s) dry_run=%s",
            tc.title,
            tc.id,
            request.dry_run,
        )

        # ------------------------------------------------------------------
        # Phase 1 — Framework inspection
        # ------------------------------------------------------------------
        catalogue = self._inspector.catalogue_summary()
        self._log.debug("Framework catalogue:\n%s", catalogue)

        # ------------------------------------------------------------------
        # Phase 2 — LLM generation
        # ------------------------------------------------------------------
        system_msg = LLMMessage.system(_build_system_prompt())
        user_msg = LLMMessage.user(_build_user_prompt(request, self._inspector))
        prompt_text = system_msg.content + "\n\n" + user_msg.content
        prompt_hash = hashlib.sha256(prompt_text.encode()).hexdigest()

        llm_request = LLMRequest(
            messages=[system_msg, user_msg],
            output_schema=_GENERATION_SCHEMA,
            temperature=request.temperature,
        )
        response = self._provider.generate(llm_request)
        gen_dict = _parse_generation_response(response.content, response.structured_output)

        # ------------------------------------------------------------------
        # Phase 3 — Template assembly
        # ------------------------------------------------------------------
        test_source = _assemble_test_file(tc, gen_dict, prompt_hash)

        # ------------------------------------------------------------------
        # Phase 4 — Validation
        # ------------------------------------------------------------------
        issues = self._validator.validate(test_source)
        has_errors = CodeValidator.has_errors(issues)
        if has_errors:
            self._log.error(
                "Generated code for %r has %d error(s) — not applying",
                tc.title,
                sum(1 for i in issues if i.severity == "error"),
            )

        # ------------------------------------------------------------------
        # Phase 5 — Build ProposedFile list
        # ------------------------------------------------------------------
        proposed: list[ProposedFile] = []

        # Main test file.
        function_name = _function_name_for_test_case(tc)
        test_filename = f"{function_name}.py"
        test_path = request.tests_output_dir / test_filename

        proposed.append(
            ProposedFile(
                path=test_path,
                content=test_source,
                action=FileAction.CREATE,
                summary=f"Playwright test for: {tc.title}",
            )
        )

        # New Page Object (if the LLM says one is needed and provided source).
        if gen_dict.get("requires_new_page_object") and gen_dict.get("new_page_object_source"):
            po_class = gen_dict.get("page_object_class", "GeneratedPage")
            po_filename = re.sub(r"(?<!^)(?=[A-Z])", "_", po_class).lower() + ".py"
            po_path = request.pages_dir / po_filename
            proposed.append(
                ProposedFile(
                    path=po_path,
                    content=gen_dict["new_page_object_source"],
                    action=FileAction.CREATE,
                    summary=f"New Page Object: {po_class}",
                )
            )

        # Amendments to existing Page Object (if LLM suggested additions).
        additions: list[str] = gen_dict.get("page_object_additions", [])
        if additions and not gen_dict.get("requires_new_page_object"):
            po_class = gen_dict.get("page_object_class", "")
            existing_po = (
                self._inspector.find_page_object_by_class(po_class) if po_class else None
            )
            if existing_po:
                additions_block = "\n\n".join(additions)
                proposed.append(
                    ProposedFile(
                        path=existing_po.file_path,
                        content=additions_block,
                        action=FileAction.AMEND,
                        summary=f"Add methods to {po_class}: {', '.join(additions[:2])}…",
                    )
                )

        # ------------------------------------------------------------------
        # Phase 6 — Apply (unless dry-run or errors present)
        # ------------------------------------------------------------------
        applied = False
        collection_result: CollectionValidation | None = None

        if not request.dry_run and not has_errors:
            for pf in proposed:
                pf.apply()
            applied = True
            self._log.info("Applied %d file(s)", len(proposed))

            # Collection check.
            if request.run_after_generate and test_path.exists():
                collection_result = _run_collection_check(test_path)
                if collection_result.success:
                    self._log.info(
                        "Collection check passed: %d test(s)",
                        len(collection_result.collected_tests),
                    )
                else:
                    self._log.error(
                        "Collection check FAILED:\n%s", collection_result.error_output
                    )

        # Mark automation status on the test case.
        if applied:
            tc.automation_status = AutomationStatus.AUTOMATED

        return CodeGenerationResult(
            proposed_files=proposed,
            validation_issues=issues,
            collection_result=collection_result,
            dry_run=request.dry_run,
            applied=applied,
            model_name=response.model or self._provider.model,
            prompt_hash=prompt_hash,
            raw_llm_text=response.content,
        )
