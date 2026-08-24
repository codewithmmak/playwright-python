"""Test Planner Agent.

This agent takes a ``Requirement``, its acceptance criteria, and an existing
test inventory and produces a strategic ``TestPlan`` — deciding *what* to
test and *how* to organise it, without generating any test implementation.

Relationship to ``TestGenerationAgent``
----------------------------------------
The two agents have complementary, non-overlapping roles:

- ``TestGenerationAgent`` — *generates* individual ``TestCase`` objects with
  steps and assertions for a single requirement.
- ``TestPlannerAgent``    — *organises* tests into a ``TestPlan``, determines
  scope, assigns existing cases to execution tiers (smoke / regression /
  integration), identifies coverage gaps, and establishes traceability.

The typical pipeline order is:

  1. ``TestPlannerAgent.plan()``     → ``PlanningResult`` (strategy + gaps)
  2. ``TestGenerationAgent.generate()`` (once per gap identified by planner)
  3. Merge generated test IDs back into the plan

Architecture rules
-------------------
- Depends only on ``LLMProviderProtocol`` — never on a concrete adapter.
- Produces ``TestPlan`` (existing domain model) as primary output.
- No implementation code generated — no steps, no assertions.
- All domain objects come from ``models.domain``.
- Deterministic assembly: the LLM provides strategic advice; the agent
  assembles the ``TestPlan`` programmatically from that advice.

Usage
-----
::

    from llm import create_provider
    from agents.test_planning import TestPlannerAgent, PlanningRequest
    from models.domain import Requirement, TestCase

    agent = TestPlannerAgent(provider=create_provider())
    result = agent.plan(PlanningRequest(
        requirement=req,
        existing_test_cases=my_test_inventory,
    ))

    plan: TestPlan = result.plan
    print(f"Smoke:       {len(result.smoke_ids)} tests")
    print(f"Regression:  {len(result.regression_ids)} tests")
    print(f"Gaps:        {result.coverage_gaps}")
"""

from __future__ import annotations

import hashlib
import json
import re
import textwrap
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from framework.core.logging import get_logger
from llm.base import LLMMessage, LLMProviderProtocol, LLMRequest
from models.domain import (
    Priority,
    Requirement,
    TestCase,
    TestPlan,
    TestType,
)

logger = get_logger("agents.test_planning")

_AGENT_NAME = "TestPlannerAgent"
_AGENT_VERSION = "1.0.0"


# ===========================================================================
# Supporting enumerations
# ===========================================================================


class CoverageLayer(str, Enum):
    """System layers that the test plan should validate."""

    UI = "ui"
    API = "api"
    DB = "db"
    INTEGRATION = "integration"


# ===========================================================================
# Input dataclass
# ===========================================================================


@dataclass
class PlanningRequest:
    """Everything the planner needs to build a test plan.

    Attributes:
        requirement:          The requirement to plan tests for.
        acceptance_criteria:  Supplementary criteria merged with those already
                              on the requirement.
        existing_test_cases:  Current test inventory for this requirement.
                              The planner assigns these to tiers and identifies
                              gaps against them.
        app_context:          Free-text description of the application, its
                              architecture layers, and integration points.
                              Helps the LLM identify which coverage layers
                              (UI/API/DB) are relevant.
        environment:          Target execution environment written into the plan.
        temperature:          Per-call temperature override.
    """

    requirement: Requirement
    acceptance_criteria: list[str] = field(default_factory=list)
    existing_test_cases: list[TestCase] = field(default_factory=list)
    app_context: str = ""
    environment: str = "local"
    temperature: float | None = 0.1


# ===========================================================================
# Output dataclass
# ===========================================================================


@dataclass
class PlanningResult:
    """Output of ``TestPlannerAgent.plan()``.

    The primary output is a populated ``TestPlan`` domain object.  All other
    fields are planning metadata that agents and CI pipelines can inspect.

    Attributes:
        plan:               The assembled ``TestPlan`` domain object.
        requirement_id:     ID of the source requirement.
        scope_summary:      One-paragraph description of what this plan covers.
        coverage_layers:    Which system layers the plan validates.
        smoke_ids:          Test case IDs recommended for the smoke tier.
        regression_ids:     Test case IDs recommended for regression.
        integration_ids:    Test case IDs for cross-component / integration.
        coverage_gaps:      Scenarios identified as missing from the inventory.
        dependencies:       Ordered dependency groups (e.g. auth must run before
                            data tests).
        test_type_breakdown: Count of existing tests per ``TestType``.
        priority_rationale: LLM explanation of how priority was determined.
        model_name:         LLM model that produced the strategic advice.
        prompt_hash:        SHA-256 of the planning prompt.
        raw_llm_text:       Raw LLM response for audit.
    """

    plan: TestPlan
    requirement_id: str
    scope_summary: str = ""
    coverage_layers: list[CoverageLayer] = field(default_factory=list)
    smoke_ids: list[str] = field(default_factory=list)
    regression_ids: list[str] = field(default_factory=list)
    integration_ids: list[str] = field(default_factory=list)
    coverage_gaps: list[str] = field(default_factory=list)
    dependencies: list[list[str]] = field(default_factory=list)
    test_type_breakdown: dict[str, int] = field(default_factory=dict)
    priority_rationale: str = ""
    model_name: str = ""
    prompt_hash: str = ""
    raw_llm_text: str = ""


# ===========================================================================
# LLM output schema
# ===========================================================================

_PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": [
        "scope_summary",
        "coverage_layers",
        "smoke_test_titles",
        "regression_test_titles",
        "integration_test_titles",
        "coverage_gaps",
        "dependencies",
        "priority_rationale",
    ],
    "properties": {
        "scope_summary": {
            "type": "string",
            "description": "One-paragraph description of what this test plan covers.",
        },
        "coverage_layers": {
            "type": "array",
            "items": {"type": "string", "enum": ["ui", "api", "db", "integration"]},
            "description": "System layers this plan validates.",
        },
        "smoke_test_titles": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Titles of existing tests recommended for the SMOKE tier — "
                "fast critical-path sanity checks run on every build."
            ),
        },
        "regression_test_titles": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Titles of existing tests for the REGRESSION tier — "
                "comprehensive coverage run before releases."
            ),
        },
        "integration_test_titles": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Titles of existing tests that validate cross-component behaviour."
            ),
        },
        "coverage_gaps": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Scenarios or acceptance criteria NOT covered by any existing test."
                " Each gap is one sentence describing what is missing."
            ),
        },
        "dependencies": {
            "type": "array",
            "items": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Ordered group of test titles that must run in sequence.",
            },
            "description": (
                "Dependency groups — each inner array lists test titles that must "
                "execute in the given order relative to each other."
            ),
        },
        "priority_rationale": {
            "type": "string",
            "description": "Brief explanation of how test priority was determined.",
        },
    },
}


# ===========================================================================
# Prompt builders
# ===========================================================================


def _build_system_prompt() -> str:
    return textwrap.dedent("""
        You are a senior QA architect specialising in test strategy and planning.
        Your task is to analyse a software requirement and an existing test inventory
        and produce a structured test plan.

        STRICT RULES — violations will cause the output to be discarded:
        1. Return ONLY valid JSON matching the provided schema.  No prose, no markdown
           fences, no explanations outside the JSON.
        2. Do NOT generate test steps, assertion code, or implementation details.
           This is a planning task, not a generation task.
        3. Reference existing tests by their EXACT title as given in the inventory.
        4. smoke_test_titles must be a strict subset of the existing test inventory.
        5. regression_test_titles must include ALL relevant existing tests.
        6. Identify coverage_gaps by comparing acceptance criteria against the
           existing inventory — list what is missing, not what exists.
        7. dependencies must only reference titles that appear in the inventory.
        8. Keep scope_summary concise (2–4 sentences).
    """).strip()


def _build_user_prompt(request: PlanningRequest) -> str:
    req = request.requirement

    # Merge acceptance criteria.
    all_ac = list(req.acceptance_criteria) + [
        ac for ac in request.acceptance_criteria
        if ac not in req.acceptance_criteria
    ]
    ac_text = "\n".join(f"  - {ac}" for ac in all_ac) if all_ac else "  (none provided)"

    # Summarise existing test inventory.
    if request.existing_test_cases:
        inventory_lines = []
        for tc in request.existing_test_cases:
            tags_str = ", ".join(tc.tags) if tc.tags else "none"
            inventory_lines.append(
                f"  - [{tc.test_type}] [{tc.priority}] \"{tc.title}\" (tags: {tags_str})"
            )
        inventory_text = "\n".join(inventory_lines)
    else:
        inventory_text = "  (none — test inventory is empty)"

    context_text = (
        f"\nAPPLICATION CONTEXT:\n{request.app_context}"
        if request.app_context else ""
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

        EXISTING TEST INVENTORY ({len(request.existing_test_cases)} tests):
        {inventory_text}

        ENVIRONMENT: {request.environment}

        PLANNING INSTRUCTIONS:
        1. Determine the scope: what system behaviour does this requirement exercise?
        2. Identify coverage layers needed: UI, API, DB, integration.
        3. From the inventory, classify tests into tiers:
           - SMOKE: fast, critical-path, run on every build (≤20% of tests).
           - REGRESSION: full coverage, run before releases (all relevant tests).
           - INTEGRATION: cross-component, long-running.
        4. Identify gaps: acceptance criteria not covered by any existing test.
        5. Identify dependencies: which tests must run before others.
        6. Explain priority rationale based on requirement priority and risk.
    """).strip()


# ===========================================================================
# LLM response parser
# ===========================================================================


def _parse_plan_response(
    raw_text: str, structured: dict[str, Any] | None
) -> dict[str, Any]:
    """Extract the planning dict from the LLM response.

    Returns a ``dict`` with the schema keys, or an empty dict on failure.
    """
    # 1. Structured output path (preferred).
    if structured and isinstance(structured, dict) and "scope_summary" in structured:
        return structured

    # 2. Parse raw text — strip fences.
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)

    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass

    # 3. Scan for JSON objects from longest match.
    for start_pos in range(len(text)):
        if text[start_pos] != "{":
            continue
        for end in range(len(text), start_pos, -1):
            if text[end - 1] != "}":
                continue
            try:
                data = json.loads(text[start_pos:end])
                if isinstance(data, dict) and "scope_summary" in data:
                    return data
                break
            except json.JSONDecodeError:
                continue

    logger.warning("Could not parse planning response from LLM text (len=%d)", len(raw_text))
    return {}


# ===========================================================================
# Deterministic plan assembly
# ===========================================================================


def _build_test_type_breakdown(test_cases: list[TestCase]) -> dict[str, int]:
    """Count existing tests per TestType."""
    counts: dict[str, int] = {}
    for tc in test_cases:
        key = tc.test_type.value
        counts[key] = counts.get(key, 0) + 1
    return counts


def _resolve_ids_by_title(
    titles: list[str], inventory: list[TestCase]
) -> list[str]:
    """Map LLM-returned titles to their TestCase IDs using exact or fuzzy match.

    Exact match is tried first; if that fails, a case-insensitive strip match
    is tried.  Titles not found in the inventory are silently dropped.
    """
    by_exact: dict[str, str] = {tc.title: tc.id for tc in inventory}
    by_lower: dict[str, str] = {tc.title.lower().strip(): tc.id for tc in inventory}

    resolved: list[str] = []
    seen: set[str] = set()
    for title in titles:
        tc_id = by_exact.get(title) or by_lower.get(title.lower().strip())
        if tc_id and tc_id not in seen:
            resolved.append(tc_id)
            seen.add(tc_id)
    return resolved


def _infer_coverage_layers(
    llm_layers: list[str], existing: list[TestCase], app_context: str
) -> list[CoverageLayer]:
    """Produce a de-duplicated list of CoverageLayer values.

    The LLM suggestion is taken as the primary source.  Tags on existing
    test cases are used to supplement it.  Unknown strings are silently
    dropped.
    """
    found: set[CoverageLayer] = set()

    valid = {cl.value for cl in CoverageLayer}
    for raw in llm_layers:
        normalised = raw.lower().strip()
        if normalised in valid:
            found.add(CoverageLayer(normalised))

    # Supplement from existing test tags.
    tag_to_layer: dict[str, CoverageLayer] = {
        "ui": CoverageLayer.UI,
        "api": CoverageLayer.API,
        "db": CoverageLayer.DB,
        "integration": CoverageLayer.INTEGRATION,
    }
    for tc in existing:
        for tag in tc.tags:
            layer = tag_to_layer.get(tag.lower())
            if layer:
                found.add(layer)

    # Supplement from app_context keywords.
    ctx_lower = app_context.lower()
    if any(kw in ctx_lower for kw in ("ui", "browser", "frontend", "playwright")):
        found.add(CoverageLayer.UI)
    if any(kw in ctx_lower for kw in ("api", "rest", "endpoint", "http")):
        found.add(CoverageLayer.API)
    if any(kw in ctx_lower for kw in ("db", "database", "sql", "postgres", "sqlite")):
        found.add(CoverageLayer.DB)

    return sorted(found, key=lambda cl: cl.value)


def _determine_plan_priority(
    requirement: Requirement, smoke_count: int, total_count: int
) -> Priority:
    """Derive plan-level priority from the requirement and coverage statistics."""
    if requirement.priority in (Priority.CRITICAL, Priority.HIGH):
        return requirement.priority
    if smoke_count > 0 and total_count > 0 and smoke_count / total_count > 0.5:
        return Priority.HIGH
    return requirement.priority


def _assemble_plan(
    request: PlanningRequest,
    plan_dict: dict[str, Any],
    smoke_ids: list[str],
    regression_ids: list[str],
    integration_ids: list[str],
    coverage_layers: list[CoverageLayer],
) -> TestPlan:
    """Build the ``TestPlan`` domain object from resolved IDs and layers.

    All test case IDs from all tiers are merged (deduplicated) into
    ``test_case_ids``.  Tags are derived from the coverage layers and the
    requirement's priority.
    """
    all_ids_ordered: list[str] = []
    seen_ids: set[str] = set()
    for tc_id in smoke_ids + regression_ids + integration_ids:
        if tc_id not in seen_ids:
            all_ids_ordered.append(tc_id)
            seen_ids.add(tc_id)

    tags: list[str] = [layer.value for layer in coverage_layers]
    if request.requirement.priority in (Priority.CRITICAL, Priority.HIGH):
        if "critical" not in tags:
            tags.append("critical")

    scope_summary = plan_dict.get("scope_summary", "")
    description = scope_summary or (
        f"Test plan for: {request.requirement.title}"
    )

    return TestPlan(
        title=f"Test Plan — {request.requirement.title}",
        description=description,
        requirement_ids=[request.requirement.id],
        test_case_ids=all_ids_ordered,
        environment=request.environment,
        tags=tags,
    )


# ===========================================================================
# Main agent
# ===========================================================================


class TestPlannerAgent:
    """Organises existing test cases into a strategic ``TestPlan``.

    The agent:
    1. Builds a structured prompt with the requirement and test inventory.
    2. Calls the LLM for strategic planning advice.
    3. Deterministically resolves LLM title references to TestCase IDs.
    4. Assembles the ``TestPlan`` domain object.
    5. Returns a ``PlanningResult`` with the plan and full planning metadata.

    The agent does NOT:
    - Generate test steps, assertions, or any implementation code.
    - Create new ``TestCase`` objects (it works with the existing inventory).
    - Duplicate ``TestCaseValidator`` logic.

    Args:
        provider: Any ``LLMProviderProtocol``-compliant object.
    """

    def __init__(self, provider: LLMProviderProtocol) -> None:
        if not isinstance(provider, LLMProviderProtocol):
            raise TypeError(
                f"provider must satisfy LLMProviderProtocol, "
                f"got {type(provider).__name__}"
            )
        self._provider = provider
        self._log = get_logger("agents.test_planning")

    def plan(self, request: PlanningRequest) -> PlanningResult:
        """Build a strategic test plan for the given requirement.

        Args:
            request: A fully-populated ``PlanningRequest``.

        Returns:
            ``PlanningResult`` containing the ``TestPlan`` and planning metadata.
        """
        req = request.requirement
        self._log.info(
            "Planning tests for requirement %r (id=%s) — inventory=%d",
            req.title,
            req.id,
            len(request.existing_test_cases),
        )

        system_msg = LLMMessage.system(_build_system_prompt())
        user_msg = LLMMessage.user(_build_user_prompt(request))
        prompt_text = system_msg.content + "\n\n" + user_msg.content
        prompt_hash = hashlib.sha256(prompt_text.encode()).hexdigest()

        llm_request = LLMRequest(
            messages=[system_msg, user_msg],
            output_schema=_PLAN_SCHEMA,
            temperature=request.temperature,
        )

        response = self._provider.generate(llm_request)
        plan_dict = _parse_plan_response(response.content, response.structured_output)

        self._log.info(
            "LLM plan received for %r — scope=%r",
            req.title,
            plan_dict.get("scope_summary", "")[:80],
        )

        inventory = request.existing_test_cases

        # Resolve tier assignments from LLM-returned titles to IDs.
        smoke_ids = _resolve_ids_by_title(
            plan_dict.get("smoke_test_titles", []), inventory
        )
        regression_ids = _resolve_ids_by_title(
            plan_dict.get("regression_test_titles", []), inventory
        )
        integration_ids = _resolve_ids_by_title(
            plan_dict.get("integration_test_titles", []), inventory
        )

        # If the LLM returned no tier assignments, fall back to deterministic
        # defaults so the plan is still useful.
        if not smoke_ids and not regression_ids and inventory:
            smoke_ids, regression_ids, integration_ids = _default_tier_assignment(
                inventory
            )

        coverage_layers = _infer_coverage_layers(
            plan_dict.get("coverage_layers", []),
            inventory,
            request.app_context,
        )

        plan = _assemble_plan(
            request=request,
            plan_dict=plan_dict,
            smoke_ids=smoke_ids,
            regression_ids=regression_ids,
            integration_ids=integration_ids,
            coverage_layers=coverage_layers,
        )

        self._log.info(
            "Plan assembled: total=%d smoke=%d regression=%d integration=%d gaps=%d",
            len(plan.test_case_ids),
            len(smoke_ids),
            len(regression_ids),
            len(integration_ids),
            len(plan_dict.get("coverage_gaps", [])),
        )

        return PlanningResult(
            plan=plan,
            requirement_id=req.id,
            scope_summary=plan_dict.get("scope_summary", ""),
            coverage_layers=coverage_layers,
            smoke_ids=smoke_ids,
            regression_ids=regression_ids,
            integration_ids=integration_ids,
            coverage_gaps=plan_dict.get("coverage_gaps", []),
            dependencies=plan_dict.get("dependencies", []),
            test_type_breakdown=_build_test_type_breakdown(inventory),
            priority_rationale=plan_dict.get("priority_rationale", ""),
            model_name=response.model or self._provider.model,
            prompt_hash=prompt_hash,
            raw_llm_text=response.content,
        )


# ===========================================================================
# Deterministic fallback tier assignment
# ===========================================================================


def _default_tier_assignment(
    inventory: list[TestCase],
) -> tuple[list[str], list[str], list[str]]:
    """Assign tiers without the LLM when the response provides no titles.

    Rules (deterministic, no LLM required):
    - SMOKE: tests tagged "smoke", or priority CRITICAL, or TestType.SMOKE
    - INTEGRATION: tests tagged "integration" or TestType.INTEGRATION
    - REGRESSION: all remaining tests (plus smoke, since regression ⊇ smoke)
    """
    smoke_ids: list[str] = []
    regression_ids: list[str] = []
    integration_ids: list[str] = []

    for tc in inventory:
        is_smoke = (
            "smoke" in tc.tags
            or tc.priority == Priority.CRITICAL
            or tc.test_type == TestType.SMOKE
        )
        is_integration = (
            "integration" in tc.tags
            or tc.test_type == TestType.INTEGRATION
        )

        if is_smoke:
            smoke_ids.append(tc.id)
        if is_integration:
            integration_ids.append(tc.id)
        # All tests belong in regression.
        regression_ids.append(tc.id)

    return smoke_ids, regression_ids, integration_ids
