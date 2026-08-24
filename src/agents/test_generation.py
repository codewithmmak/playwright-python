"""Test Case Generator Agent.

This agent converts a ``Requirement`` (plus acceptance criteria and optional
context) into a validated set of ``GeneratedTest`` domain objects.  It is
the first agent in the QA pipeline and feeds its output directly into
``TestPlan`` construction and the code synthesis step.

Architecture rules observed
----------------------------
- The agent depends on ``LLMProviderProtocol`` — never on a concrete adapter.
- No Playwright imports, no playwright code generation.
- All domain objects are ``models.domain`` types.
- Post-LLM deterministic validation is applied before any output is returned.
- The agent is instantiated with a provider injected by the caller (or the
  factory); it never calls ``create_provider()`` internally.

Usage
-----
::

    from llm import create_provider
    from agents.test_generation import TestGenerationAgent, GenerationRequest
    from models.domain import Requirement, Priority

    req = Requirement(
        title="User Login",
        description="Users must be able to authenticate with email + password.",
        acceptance_criteria=[
            "Valid credentials redirect to dashboard",
            "Invalid credentials show error message",
            "Account locked after 5 failed attempts",
        ],
        priority=Priority.CRITICAL,
    )

    agent = TestGenerationAgent(provider=create_provider())
    result = agent.generate(GenerationRequest(requirement=req))

    for gt in result.generated_tests:
        print(gt.test_case.title, gt.test_case.tags)

    save_as_markdown(result, Path("output/login_tests.md"))
"""

from __future__ import annotations

import hashlib
import json
import re
import textwrap
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from framework.core.logging import get_logger
from llm.base import LLMMessage, LLMProviderProtocol, LLMRequest
from models.domain import (
    AutomationStatus,
    GeneratedTest,
    Priority,
    Requirement,
    TestCase,
    TestSource,
    TestStep,
    TestType,
)

logger = get_logger("agents.test_generation")

_AGENT_NAME = "TestGenerationAgent"
_AGENT_VERSION = "1.0.0"


# ===========================================================================
# Enumerations
# ===========================================================================


class ScenarioType(str, Enum):
    """Test scenario categories the agent is asked to cover."""

    POSITIVE = "positive"
    NEGATIVE = "negative"
    BOUNDARY = "boundary"
    VALIDATION = "validation"
    INTEGRATION = "integration"


# ===========================================================================
# Input / output dataclasses
# ===========================================================================


@dataclass
class GenerationRequest:
    """Everything the agent needs to generate test cases for one requirement.

    Attributes:
        requirement:        The ``Requirement`` to generate tests for.
        acceptance_criteria: Explicit criteria supplementing those already on
                             the requirement.  Merged with
                             ``requirement.acceptance_criteria``.
        existing_test_titles: Titles of already-existing tests — used to
                              suppress near-duplicate generation.
        app_context:        Free-text description of the application,
                            technology stack, or domain.  Helps the LLM
                            generate more realistic test data and steps.
        scenario_types:     Which scenario families to generate.  Defaults to
                            all five types.
        max_test_cases:     Upper bound on the number of test cases to request.
                            The LLM may return fewer.
        temperature:        Per-call temperature override (lower = more
                            deterministic).  ``None`` uses the provider default.
    """

    requirement: Requirement
    acceptance_criteria: list[str] = field(default_factory=list)
    existing_test_titles: list[str] = field(default_factory=list)
    app_context: str = ""
    scenario_types: list[ScenarioType] = field(
        default_factory=lambda: list(ScenarioType)
    )
    max_test_cases: int = 20
    temperature: float | None = 0.2


@dataclass
class ValidationError:
    """A single issue found during post-LLM deterministic validation.

    Attributes:
        test_title:  Title of the offending test case (best-effort).
        field:       Name of the field that failed validation.
        message:     Human-readable description of the problem.
        auto_fixed:  ``True`` when the validator corrected the issue
                     automatically rather than rejecting the test.
    """

    test_title: str
    field: str
    message: str
    auto_fixed: bool = False


@dataclass
class GenerationResult:
    """Output of a single ``TestGenerationAgent.generate()`` call.

    Attributes:
        generated_tests:   Validated ``GeneratedTest`` objects, one per
                           accepted test case.
        requirement_id:    ID of the source requirement.
        scenario_counts:   How many tests were generated per scenario type.
        validation_errors: Issues found and either auto-fixed or rejected.
        rejected_count:    Number of LLM-proposed tests that were dropped.
        raw_llm_text:      The raw LLM response for audit / debugging.
        model_name:        LLM model that produced the response.
        prompt_hash:       SHA-256 of the generation prompt.
    """

    generated_tests: list[GeneratedTest]
    requirement_id: str
    scenario_counts: dict[str, int] = field(default_factory=dict)
    validation_errors: list[ValidationError] = field(default_factory=list)
    rejected_count: int = 0
    raw_llm_text: str = ""
    model_name: str = ""
    prompt_hash: str = ""

    @property
    def test_cases(self) -> list[TestCase]:
        """Convenience accessor returning the inner TestCase for each result."""
        return [gt.test_case for gt in self.generated_tests]


# ===========================================================================
# Deterministic post-LLM validator
# ===========================================================================

# Patterns that indicate Playwright-specific code leaked into a step.
_PLAYWRIGHT_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bpage\.(goto|click|fill|locator|expect|wait_for)\b", re.I),
    re.compile(r"\bexpect\s*\(", re.I),
    re.compile(r"\bplaywright\b", re.I),
    re.compile(r"\bfrom\s+playwright\b", re.I),
    re.compile(r"\bimport\s+playwright\b", re.I),
    re.compile(r"\basync\s+def\s+test_", re.I),
]

# Valid pytest marker names that the agent may assign.
_VALID_TAGS: frozenset[str] = frozenset(
    {
        "smoke",
        "regression",
        "integration",
        "critical",
        "ui",
        "api",
        "db",
        "slow",
        "unit",
        "generated",
        "positive",
        "negative",
        "boundary",
        "validation",
    }
)

# Mapping from TestType to base tags assigned automatically.
_TYPE_TAGS: dict[TestType, list[str]] = {
    TestType.SMOKE: ["smoke"],
    TestType.REGRESSION: ["regression"],
    TestType.INTEGRATION: ["integration"],
    TestType.SECURITY: ["regression"],
    TestType.PERFORMANCE: ["slow"],
    TestType.FUNCTIONAL: [],
    TestType.ACCESSIBILITY: [],
    TestType.EXPLORATORY: [],
    TestType.UNIT: ["unit"],
}


class TestCaseValidator:
    """Applies deterministic rules to LLM-produced test cases.

    Rules applied (in order):
    1. Title must be non-empty.
    2. Steps must be non-empty list (auto-add a single placeholder step if
       the LLM returned an empty list; only if description is non-empty).
    3. Step actions must not contain Playwright API calls.
    4. Steps are re-numbered sequentially from 1 (auto-fix).
    5. expected_results must be non-empty (auto-add from description).
    6. Traceability must include the requirement ID (auto-add).
    7. source is forced to GENERATED (auto-fix).
    8. automation_status is forced to CANDIDATE (auto-fix).
    9. Tags are sanitised (unknown tags removed; type-based tags added).
    10. Duplicate titles within the batch are rejected.
    11. Tags always include "generated" (auto-add).
    """

    def __init__(self, requirement_id: str) -> None:
        self._requirement_id = requirement_id
        self._seen_titles: set[str] = set()
        self.errors: list[ValidationError] = []
        self.rejected_count: int = 0

    def validate(self, tc: TestCase) -> TestCase | None:
        """Validate and mutate *tc* in place.

        Returns the (possibly corrected) TestCase, or ``None`` if it must
        be rejected outright.
        """
        title_lower = tc.title.strip().lower()

        # Rule 1 — title non-empty
        if not tc.title.strip():
            self._reject(tc, "title", "Empty title")
            return None

        # Rule 10 — duplicate title
        if title_lower in self._seen_titles:
            self._reject(tc, "title", f"Duplicate title: {tc.title!r}")
            return None
        self._seen_titles.add(title_lower)

        # Rule 3 — no Playwright code in steps
        for step in tc.steps:
            for pattern in _PLAYWRIGHT_PATTERNS:
                if pattern.search(step.action):
                    self._reject(
                        tc,
                        "steps",
                        f"Step {step.order} contains Playwright code: {step.action[:80]!r}",
                    )
                    return None

        # Rule 2 — steps non-empty (auto-fix)
        if not tc.steps:
            if tc.description:
                placeholder = TestStep(
                    order=1,
                    action=f"Execute: {tc.description[:120]}",
                    expected_result=tc.expected_results[0] if tc.expected_results else "",
                )
                tc.steps = [placeholder]
                self._warn(tc, "steps", "Empty steps — inserted placeholder step", auto_fixed=True)
            else:
                self._reject(tc, "steps", "Empty steps and no description to derive from")
                return None

        # Rule 4 — re-number steps sequentially (auto-fix)
        for i, step in enumerate(tc.steps, start=1):
            if step.order != i:
                step.order = i
                self._warn(tc, "steps", f"Re-numbered step to order={i}", auto_fixed=True)

        # Rule 5 — expected_results non-empty (auto-fix)
        if not tc.expected_results:
            fallback = tc.description or tc.title
            tc.expected_results = [f"Outcome as specified: {fallback[:120]}"]
            self._warn(tc, "expected_results", "Empty expected_results — derived from description", auto_fixed=True)

        # Rule 6 — traceability includes requirement_id (auto-fix)
        if self._requirement_id and self._requirement_id not in tc.traceability:
            tc.traceability = [self._requirement_id] + list(tc.traceability)
            self._warn(tc, "traceability", "Requirement ID added to traceability", auto_fixed=True)

        # Rule 7 — source = GENERATED (auto-fix)
        if tc.source != TestSource.GENERATED:
            tc.source = TestSource.GENERATED
            self._warn(tc, "source", "source forced to GENERATED", auto_fixed=True)

        # Rule 8 — automation_status = CANDIDATE (auto-fix)
        if tc.automation_status not in (AutomationStatus.CANDIDATE, AutomationStatus.AUTOMATED):
            tc.automation_status = AutomationStatus.CANDIDATE
            self._warn(tc, "automation_status", "automation_status set to CANDIDATE", auto_fixed=True)

        # Rule 9 — sanitise tags + add type-based tags
        clean_tags: list[str] = []
        for tag in tc.tags:
            normalised = tag.lower().strip().replace(" ", "_").replace("-", "_")
            if normalised in _VALID_TAGS:
                clean_tags.append(normalised)
            # else: silently drop unknown tags

        type_tags = _TYPE_TAGS.get(tc.test_type, [])
        for t in type_tags:
            if t not in clean_tags:
                clean_tags.append(t)

        # Rule 11 — always include "generated"
        if "generated" not in clean_tags:
            clean_tags.append("generated")

        # Priority-based tags — always add both smoke + critical for CRITICAL tests.
        if tc.priority == Priority.CRITICAL:
            if "smoke" not in clean_tags:
                clean_tags.append("smoke")
            if "critical" not in clean_tags:
                clean_tags.append("critical")

        tc.tags = clean_tags

        return tc

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _reject(self, tc: TestCase, field_name: str, message: str) -> None:
        logger.warning("Rejected test case %r — %s: %s", tc.title, field_name, message)
        self.errors.append(
            ValidationError(test_title=tc.title, field=field_name, message=message)
        )
        self.rejected_count += 1

    def _warn(self, tc: TestCase, field_name: str, message: str, *, auto_fixed: bool) -> None:
        logger.debug("Auto-fixed %r — %s: %s", tc.title, field_name, message)
        self.errors.append(
            ValidationError(
                test_title=tc.title,
                field=field_name,
                message=message,
                auto_fixed=auto_fixed,
            )
        )


# ===========================================================================
# LLM output schema
# ===========================================================================

# JSON Schema sent to the LLM via LLMRequest.output_schema.
# Matches the fields the agent will parse into TestCase objects.
_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["test_cases"],
    "properties": {
        "test_cases": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["title", "description", "preconditions", "steps",
                             "expected_results", "priority", "test_type", "tags",
                             "scenario_type"],
                "properties": {
                    "title": {"type": "string"},
                    "description": {"type": "string"},
                    "preconditions": {"type": "array", "items": {"type": "string"}},
                    "steps": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["order", "action"],
                            "properties": {
                                "order": {"type": "integer", "minimum": 1},
                                "action": {"type": "string"},
                                "expected_result": {"type": "string"},
                                "data": {"type": "string"},
                            },
                        },
                    },
                    "expected_results": {"type": "array", "items": {"type": "string"}},
                    "priority": {
                        "type": "string",
                        "enum": ["critical", "high", "medium", "low"],
                    },
                    "test_type": {
                        "type": "string",
                        "enum": [
                            "functional", "integration", "regression", "smoke",
                            "performance", "security", "accessibility",
                            "exploratory", "unit",
                        ],
                    },
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "scenario_type": {
                        "type": "string",
                        "enum": ["positive", "negative", "boundary",
                                 "validation", "integration"],
                    },
                },
            },
        }
    },
}


# ===========================================================================
# Prompt builders
# ===========================================================================


def _build_system_prompt() -> str:
    return textwrap.dedent("""
        You are an expert QA engineer specialising in black-box functional testing.
        Your task is to generate structured test cases from a software requirement.

        STRICT RULES — violations will cause the output to be discarded:
        1. Return ONLY valid JSON matching the provided schema.  No prose, no markdown
           fences, no explanations outside the JSON.
        2. Do NOT generate Playwright, Selenium, or any test-automation code.
           Steps must be written in plain English describing human-level actions.
        3. Do NOT reference `page.`, `driver.`, `expect(`, `async def test_`, or
           any programming language syntax in step actions.
        4. Each test case must have at least 2 steps.
        5. Every step must have a non-empty `action`.
        6. Avoid duplicate test case titles within the same response.
        7. Steps are 1-indexed and must be numbered sequentially starting at 1.
        8. Priority must reflect the business impact: critical path → "critical",
           common paths → "high", edge cases → "medium", cosmetic → "low".
    """).strip()


def _build_user_prompt(request: GenerationRequest) -> str:
    req = request.requirement

    # Merge acceptance criteria from both sources.
    all_ac = list(req.acceptance_criteria) + [
        ac for ac in request.acceptance_criteria
        if ac not in req.acceptance_criteria
    ]
    ac_text = "\n".join(f"  - {ac}" for ac in all_ac) if all_ac else "  (none provided)"

    # Existing test titles for deduplication guidance.
    existing_text = ""
    if request.existing_test_titles:
        titles = "\n".join(f"  - {t}" for t in request.existing_test_titles)
        existing_text = f"\nEXISTING TESTS (do not duplicate):\n{titles}"

    # App context.
    context_text = f"\nAPPLICATION CONTEXT:\n{request.app_context}" if request.app_context else ""

    # Scenario type instructions.
    scenario_instructions = {
        ScenarioType.POSITIVE: "happy-path scenarios where valid input produces correct output",
        ScenarioType.NEGATIVE: "scenarios with invalid, malformed, or unexpected input",
        ScenarioType.BOUNDARY: "edge values at the limits of valid ranges (min, max, min-1, max+1)",
        ScenarioType.VALIDATION: "field validation rules (required, format, length, type constraints)",
        ScenarioType.INTEGRATION: "interactions between this feature and other system components",
    }
    scenario_text = "\n".join(
        f"  - {st.value.upper()}: {scenario_instructions[st]}"
        for st in request.scenario_types
    )

    return textwrap.dedent(f"""
        REQUIREMENT
        -----------
        ID:          {req.id}
        Title:       {req.title}
        Description: {req.description}
        Priority:    {req.priority}
        Type:        {req.type}

        ACCEPTANCE CRITERIA:
        {ac_text}
        {context_text}
        {existing_text}

        SCENARIO TYPES TO COVER:
        {scenario_text}

        INSTRUCTIONS:
        - Generate up to {request.max_test_cases} test cases.
        - Cover ALL scenario types listed above.
        - Each test case must have 2–8 steps written as plain English actions.
        - Assign `scenario_type` to each test case from the enum values.
        - Assign realistic test data in step `data` fields where relevant.
        - Set `priority` based on business impact and scenario type:
            positive critical path → "critical" or "high"
            negative/boundary → "medium"
            cosmetic validation → "low"
        - Set `test_type` accurately:
            standalone feature test → "functional"
            cross-component → "integration"
            security checks → "security"
        - Include relevant tags from: smoke, regression, integration, critical,
          ui, api, db, positive, negative, boundary, validation.
    """).strip()


# ===========================================================================
# LLM response parser
# ===========================================================================


def _parse_llm_response(raw_text: str, structured: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Extract the list of test case dicts from the LLM response.

    Tries structured output first; falls back to JSON extraction from text.
    """
    # 1. Structured output (preferred — schema-validated by the provider).
    if structured and "test_cases" in structured:
        items = structured["test_cases"]
        if isinstance(items, list):
            return items

    # 2. Parse raw text as JSON (handles providers that don't support
    #    structured output or returned the schema in plain text).
    text = raw_text.strip()
    # Strip markdown code fences if present.
    if text.startswith("```"):
        text = re.sub(r"^```[a-z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)

    # Try the full text as a JSON object with a "test_cases" key.
    try:
        data = json.loads(text)
        if isinstance(data, dict) and "test_cases" in data:
            return data["test_cases"]
        if isinstance(data, list):
            return data
    except json.JSONDecodeError:
        pass

    # 3. Scan the text for JSON objects/arrays, trying the longest match from
    #    each starting position so nested structures are captured correctly.
    candidates: list[list[dict[str, Any]]] = []
    for start_char, close_char in [("{", "}"), ("[", "]")]:
        idx = 0
        while idx < len(text):
            pos = text.find(start_char, idx)
            if pos == -1:
                break
            # Try from the longest possible substring down to find valid JSON.
            for end in range(len(text), pos, -1):
                if text[end - 1] != close_char:
                    continue
                try:
                    data = json.loads(text[pos:end])
                    if isinstance(data, dict) and "test_cases" in data:
                        items = data["test_cases"]
                        if isinstance(items, list):
                            return items   # best match found
                    elif isinstance(data, list) and data and isinstance(data[0], dict):
                        if "title" in data[0]:
                            candidates.append(data)
                    break  # valid JSON found at this position; stop extending
                except json.JSONDecodeError:
                    continue
            idx = pos + 1

    if candidates:
        return candidates[0]

    return []


def _dict_to_test_case(raw: dict[str, Any], requirement_id: str) -> TestCase | None:
    """Convert one raw LLM dict to a TestCase, returning None on failure."""
    try:
        # Build TestStep list.
        raw_steps: list[dict[str, Any]] = raw.get("steps", [])
        steps: list[TestStep] = []
        out_order = 1
        for s in raw_steps:
            action = str(s.get("action", "")).strip()
            if not action:
                continue
            steps.append(
                TestStep(
                    order=out_order,
                    action=action,
                    expected_result=str(s.get("expected_result", "")),
                    data=str(s.get("data", "")),
                )
            )
            out_order += 1

        # Coerce priority — unknown values fall back to MEDIUM.
        raw_priority = str(raw.get("priority", "medium")).lower()
        try:
            priority = Priority(raw_priority)
        except ValueError:
            priority = Priority.MEDIUM

        # Coerce test_type — unknown values fall back to FUNCTIONAL.
        raw_type = str(raw.get("test_type", "functional")).lower()
        try:
            test_type = TestType(raw_type)
        except ValueError:
            test_type = TestType.FUNCTIONAL

        # Map scenario_type to a tag string.
        scenario_tag = str(raw.get("scenario_type", "")).lower()

        # Build tags list — scenario_type becomes a tag too.
        tags: list[str] = [t.lower().strip() for t in raw.get("tags", [])]
        if scenario_tag and scenario_tag not in tags:
            tags.append(scenario_tag)

        return TestCase(
            title=str(raw.get("title", "")).strip(),
            requirement_id=requirement_id,
            description=str(raw.get("description", "")),
            preconditions=[str(p) for p in raw.get("preconditions", [])],
            steps=steps,
            expected_results=[str(r) for r in raw.get("expected_results", [])],
            priority=priority,
            test_type=test_type,
            tags=tags,
            automation_status=AutomationStatus.CANDIDATE,
            source=TestSource.GENERATED,
            traceability=[requirement_id] if requirement_id else [],
        )
    except Exception as exc:
        logger.warning("Failed to parse LLM dict to TestCase: %s | raw=%s", exc, raw)
        return None


# ===========================================================================
# Main agent
# ===========================================================================


class TestGenerationAgent:
    """Generates validated ``TestCase`` objects from a software requirement.

    The agent:
    1. Builds a structured prompt from the ``GenerationRequest``.
    2. Calls the LLM via the injected ``LLMProviderProtocol``.
    3. Parses the JSON response into ``TestCase`` domain objects.
    4. Runs ``TestCaseValidator`` (deterministic post-processing).
    5. Wraps each accepted test case in a ``GeneratedTest`` with provenance.
    6. Returns a ``GenerationResult``.

    This class never imports or instantiates a concrete LLM adapter.
    The provider must be injected at construction time.

    Args:
        provider: Any ``LLMProviderProtocol``-compliant object.
    """

    def __init__(self, provider: LLMProviderProtocol) -> None:
        if not isinstance(provider, LLMProviderProtocol):
            raise TypeError(
                f"provider must satisfy LLMProviderProtocol, got {type(provider).__name__}"
            )
        self._provider = provider
        self._log = get_logger("agents.test_generation")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(self, request: GenerationRequest) -> GenerationResult:
        """Generate and validate test cases for the given requirement.

        Args:
            request: A fully-populated ``GenerationRequest``.

        Returns:
            ``GenerationResult`` containing validated ``GeneratedTest`` objects.
        """
        req = request.requirement
        self._log.info(
            "Generating tests for requirement %r (id=%s) — scenarios=%s max=%d",
            req.title,
            req.id,
            [s.value for s in request.scenario_types],
            request.max_test_cases,
        )

        system_msg = LLMMessage.system(_build_system_prompt())
        user_msg = LLMMessage.user(_build_user_prompt(request))
        prompt_text = system_msg.content + "\n\n" + user_msg.content
        prompt_hash = hashlib.sha256(prompt_text.encode()).hexdigest()

        llm_request = LLMRequest(
            messages=[system_msg, user_msg],
            output_schema=_OUTPUT_SCHEMA,
            temperature=request.temperature,
        )

        response = self._provider.generate(llm_request)
        raw_dicts = _parse_llm_response(response.content, response.structured_output)

        self._log.info(
            "LLM returned %d raw test case(s) for requirement %r",
            len(raw_dicts),
            req.title,
        )

        validator = TestCaseValidator(requirement_id=req.id)
        generated_tests: list[GeneratedTest] = []
        scenario_counts: dict[str, int] = {st.value: 0 for st in ScenarioType}

        for raw in raw_dicts:
            tc = _dict_to_test_case(raw, req.id)
            if tc is None:
                validator.rejected_count += 1
                continue

            validated = validator.validate(tc)
            if validated is None:
                continue

            # Count by scenario type (detected from tags).
            for st in ScenarioType:
                if st.value in validated.tags:
                    scenario_counts[st.value] = scenario_counts.get(st.value, 0) + 1

            gt = GeneratedTest(
                test_case=validated,
                requirement_id=req.id,
                generator_name=_AGENT_NAME,
                model_name=response.model or self._provider.model,
                prompt_hash=prompt_hash,
                confidence=_compute_confidence(validated),
                review_status="pending",
            )
            generated_tests.append(gt)

        self._log.info(
            "Generation complete: %d accepted, %d rejected — requirement=%r",
            len(generated_tests),
            validator.rejected_count,
            req.title,
        )

        return GenerationResult(
            generated_tests=generated_tests,
            requirement_id=req.id,
            scenario_counts=scenario_counts,
            validation_errors=validator.errors,
            rejected_count=validator.rejected_count,
            raw_llm_text=response.content,
            model_name=response.model or self._provider.model,
            prompt_hash=prompt_hash,
        )


# ===========================================================================
# Confidence heuristic
# ===========================================================================


def _compute_confidence(tc: TestCase) -> float:
    """Return a [0.0, 1.0] confidence score based on test case completeness."""
    score = 0.5  # base

    if len(tc.steps) >= 3:
        score += 0.1
    if len(tc.steps) >= 5:
        score += 0.05

    if tc.description:
        score += 0.1

    if tc.preconditions:
        score += 0.1

    if len(tc.expected_results) >= 2:
        score += 0.05

    if any(step.expected_result for step in tc.steps):
        score += 0.05

    if any(step.data for step in tc.steps):
        score += 0.05

    return min(round(score, 2), 1.0)


# ===========================================================================
# Serialisation helpers
# ===========================================================================


def save_as_json(result: GenerationResult, path: Path, *, indent: int = 2) -> Path:
    """Serialise a ``GenerationResult`` to a JSON file.

    The output is a self-contained JSON document with generation metadata
    and the full list of test cases.  It can be round-tripped back through
    ``GeneratedTest.from_dict()``.

    Args:
        result: The ``GenerationResult`` to serialise.
        path:   Destination file path.  Parent directories are created.
        indent: JSON indentation level (default 2).

    Returns:
        The resolved ``Path`` that was written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    doc = {
        "requirement_id": result.requirement_id,
        "model_name": result.model_name,
        "prompt_hash": result.prompt_hash,
        "total_generated": len(result.generated_tests),
        "rejected_count": result.rejected_count,
        "scenario_counts": result.scenario_counts,
        "validation_errors": [
            {
                "test_title": e.test_title,
                "field": e.field,
                "message": e.message,
                "auto_fixed": e.auto_fixed,
            }
            for e in result.validation_errors
        ],
        "generated_tests": [gt.to_dict() for gt in result.generated_tests],
    }
    path.write_text(json.dumps(doc, indent=indent), encoding="utf-8")
    logger.info("Saved %d test cases as JSON → %s", len(result.generated_tests), path)
    return path.resolve()


def save_as_markdown(result: GenerationResult, path: Path) -> Path:
    """Serialise a ``GenerationResult`` to a Markdown file.

    Produces a human-readable document suitable for review in a pull request
    or attached to a Jira ticket.

    Args:
        result: The ``GenerationResult`` to serialise.
        path:   Destination file path.  Parent directories are created.

    Returns:
        The resolved ``Path`` that was written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []

    lines.append(f"# Generated Test Cases")
    lines.append("")
    lines.append(f"**Requirement ID:** `{result.requirement_id}`  ")
    lines.append(f"**Model:** `{result.model_name}`  ")
    lines.append(f"**Total accepted:** {len(result.generated_tests)}  ")
    lines.append(f"**Total rejected:** {result.rejected_count}  ")
    lines.append(f"**Prompt hash:** `{result.prompt_hash[:16]}…`  ")
    lines.append("")

    if result.scenario_counts:
        lines.append("## Scenario Coverage")
        lines.append("")
        for scenario, count in sorted(result.scenario_counts.items()):
            lines.append(f"- **{scenario.capitalize()}**: {count}")
        lines.append("")

    for i, gt in enumerate(result.generated_tests, start=1):
        tc = gt.test_case
        lines.append(f"---")
        lines.append("")
        lines.append(f"## {i}. {tc.title}")
        lines.append("")
        lines.append(f"| Field | Value |")
        lines.append(f"|---|---|")
        lines.append(f"| Priority | `{tc.priority}` |")
        lines.append(f"| Type | `{tc.test_type}` |")
        lines.append(f"| Tags | {', '.join(f'`{t}`' for t in tc.tags)} |")
        lines.append(f"| Automation | `{tc.automation_status}` |")
        lines.append(f"| Confidence | {gt.confidence:.0%} |")
        lines.append(f"| Review | `{gt.review_status}` |")
        lines.append("")

        if tc.description:
            lines.append(f"**Description:** {tc.description}")
            lines.append("")

        if tc.preconditions:
            lines.append("**Preconditions:**")
            for pre in tc.preconditions:
                lines.append(f"- {pre}")
            lines.append("")

        lines.append("**Steps:**")
        lines.append("")
        lines.append("| # | Action | Expected Result | Data |")
        lines.append("|---|---|---|---|")
        for step in tc.steps:
            action = step.action.replace("|", "\\|")
            expected = (step.expected_result or "").replace("|", "\\|")
            data = (step.data or "").replace("|", "\\|")
            lines.append(f"| {step.order} | {action} | {expected} | {data} |")
        lines.append("")

        if tc.expected_results:
            lines.append("**Expected Results:**")
            for er in tc.expected_results:
                lines.append(f"- {er}")
            lines.append("")

        if tc.traceability:
            lines.append(f"**Traceability:** {', '.join(tc.traceability)}")
            lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Saved %d test cases as Markdown → %s", len(result.generated_tests), path)
    return path.resolve()
