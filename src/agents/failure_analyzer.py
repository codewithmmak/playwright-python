"""Failure Analyzer Agent.

Classifies test failures into structured ``FailureAnalysis`` domain objects
using a two-phase approach:

Phase 1 — Deterministic pre-classification (no LLM)
-----------------------------------------------------
``FailurePreClassifier`` inspects the raw error text, stack trace, and pytest
output using regex patterns and keyword heuristics.  It produces a
``PreClassification`` with a preliminary ``FailureCategory`` and a set of
signal strings extracted as evidence.  This phase is instantaneous, free,
and transparent — its output is injected into the LLM prompt as a "hint"
so the model can confirm or override with higher confidence.

Phase 2 — LLM-guided deep analysis
-------------------------------------
``FailureAnalyzerAgent.analyse()`` passes the full failure context plus the
pre-classification hint to the LLM, which returns a structured JSON payload
with root cause, evidence list, suggested fix, affected component, flakiness
flag, and confidence score.  The agent assembles a ``FailureAnalysis`` domain
object from the combined output.

Architecture rules
------------------
- Depends only on ``LLMProviderProtocol`` — never on a concrete adapter.
- Read-only: the agent never modifies source files, test code, or any
  artefact.  ``test_source`` is accepted as read-only context.
- All output is a ``FailureAnalysis`` domain object from ``models.domain``.
- The pre-classifier runs first; the LLM only adds depth, not breadth.

Failure categories
------------------
+---------------------------+------------------------------------------+
| Category                  | Triggered by                             |
+===========================+==========================================+
| application_bug           | AssertionError on business data/state    |
| test_bug                  | Error in test logic / wrong assertions   |
| locator_issue             | Playwright locator / ElementNotFound     |
| timing_synchronization    | Timeout / race conditions                |
| environment               | Connection error / missing service       |
| authentication            | 401/403 / login failure / token expired  |
| data                      | Missing fixture / DB constraint          |
| configuration             | Missing env var / wrong config           |
| infrastructure            | OOM / disk full / CI agent crash         |
| unknown                   | Nothing matched                          |
+---------------------------+------------------------------------------+

Usage
-----
::

    from agents.failure_analyzer import FailureAnalyzerAgent, AnalysisRequest
    from llm import create_provider

    agent = FailureAnalyzerAgent(provider=create_provider())
    analysis: FailureAnalysis = agent.analyse(AnalysisRequest(
        test_result_id="res-001",
        test_case_id="tc-001",
        stack_trace=stack_trace_text,
        pytest_output=pytest_stdout,
        error_message="AssertionError: Expected 200 got 401",
    ))
    print(analysis.category, analysis.confidence)
    print(analysis.root_cause)
    print(analysis.suggested_fix)
"""

from __future__ import annotations

import hashlib
import json
import re
import textwrap
from dataclasses import dataclass, field
from typing import Any

from framework.core.logging import get_logger
from llm.base import LLMMessage, LLMProviderProtocol, LLMRequest
from models.domain import FailureAnalysis, FailureCategory

logger = get_logger("agents.failure_analyzer")

_AGENT_NAME = "FailureAnalyzerAgent"
_AGENT_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# All valid category values — kept in sync with the enum
# ---------------------------------------------------------------------------
_ALL_CATEGORIES: list[str] = [c.value for c in FailureCategory]


# ===========================================================================
# Input dataclass
# ===========================================================================


@dataclass
class AnalysisRequest:
    """Everything the agent needs to analyse one test failure.

    Attributes:
        test_result_id:   ID of the ``TestResult`` domain object this
                          analysis is attached to.
        test_case_id:     ID of the ``TestCase`` that failed.
        error_message:    The top-level exception/assertion message.
        stack_trace:      Full Python stack trace text.
        pytest_output:    Full pytest terminal output (stdout + stderr).
        test_function_name: Name of the failing test function.
        test_source:      Source code of the failing test file (read-only
                          context — the agent must NOT modify it).
        screenshot_path:  Path to a failure screenshot (optional).
        trace_path:       Path to a Playwright trace ZIP (optional).
        app_context:      Free-text description of the application under test.
        temperature:      LLM temperature override.
    """

    test_result_id: str
    test_case_id: str
    error_message: str = ""
    stack_trace: str = ""
    pytest_output: str = ""
    test_function_name: str = ""
    test_source: str = ""
    screenshot_path: str = ""
    trace_path: str = ""
    app_context: str = ""
    temperature: float | None = 0.1


# ===========================================================================
# Deterministic pre-classifier
# ===========================================================================


@dataclass
class PreClassification:
    """Preliminary failure classification produced without the LLM.

    Attributes:
        category:   Best-guess ``FailureCategory``.
        signals:    Keyword/pattern matches extracted as evidence strings.
        confidence: Heuristic confidence in [0.0, 1.0].
    """

    category: FailureCategory
    signals: list[str]
    confidence: float


# Pattern registry — ordered from most specific to least specific.
# Each entry: (category, compiled_pattern, short_signal_label)
# The first match wins.
_CLASSIFIER_RULES: list[tuple[FailureCategory, re.Pattern[str], str]] = [
    # -- Locator / element not found ----------------------------------------
    (
        FailureCategory.LOCATOR_ISSUE,
        re.compile(
            r"elementnotfounderror|locator.*not found"
            r"|waiting for locator|no element found|strict mode violation"
            r"|resolved to \d+ elements"
            r"|playwright.*locator.*timeout|locator.*playwright.*timeout"
            r"|get_by_role.*timeout|get_by_label.*timeout"
            r"|get_by_placeholder.*timeout|locator\(",
            re.I,
        ),
        "Playwright locator/element signal",
    ),
    # -- Timing / synchronisation -------------------------------------------
    (
        FailureCategory.TIMING_SYNCHRONIZATION,
        re.compile(
            r"playwright.*timeouterror|playwright.*timeout"
            r"|timeouterror|timeout exceeded|asyncio.*timeout"
            r"|race condition|page\.wait_for|navigation.*timeout"
            r"|network.*timeout|waitfornavigation|wait_for_url"
            r"|expect.*timeout|deadline exceeded",
            re.I,
        ),
        "Timeout/timing signal",
    ),
    # -- Authentication / authorisation -------------------------------------
    (
        FailureCategory.AUTHENTICATION,
        re.compile(
            r"401|403|unauthorized|forbidden|authentication.*fail"
            r"|login.*fail|invalid.*credential|token.*expired"
            r"|access.*denied|permission.*denied|authenticationerror",
            re.I,
        ),
        "Authentication/authorisation signal",
    ),
    # -- Infrastructure -------------------------------------------------------
    (
        FailureCategory.INFRASTRUCTURE,
        re.compile(
            r"out of memory|oom|disk.*full|no space left|segmentation fault"
            r"|killed|sigkill|container.*crash|docker.*error"
            r"|ci.*agent.*disconnect|runner.*lost|ssh.*broken pipe",
            re.I,
        ),
        "Infrastructure signal",
    ),
    # -- Environment ----------------------------------------------------------
    (
        FailureCategory.ENVIRONMENT,
        re.compile(
            r"connection.*refused|connection.*reset|address already in use"
            r"|no route to host|name.*resolution|socket.*error"
            r"|service.*unavailable|502|503|504"
            r"|failed to connect|econnrefused|network.*unreachable"
            r"|browser.*launch|playwright install",
            re.I,
        ),
        "Environment/network signal",
    ),
    # -- Configuration --------------------------------------------------------
    (
        FailureCategory.CONFIGURATION,
        re.compile(
            r"keyerror|missing.*env|environment.*variable.*not set"
            r"|configurationerror|invalid.*config|settings.*error"
            r"|missing.*setting|no such file or directory.*\.env"
            r"|secretstr.*empty|api.*key.*empty",
            re.I,
        ),
        "Configuration signal",
    ),
    # -- Test data ------------------------------------------------------------
    (
        FailureCategory.DATA,
        re.compile(
            r"integrity.*error|foreign.*key|unique.*constraint"
            r"|no rows returned|fixture.*error|fixturenotfound"
            r"|test.*data.*missing|setuperror|database.*error.*no.*data"
            r"|nullpointer.*data|none.*is not.*expected",
            re.I,
        ),
        "Test-data signal",
    ),
    # -- Test bug (assertion against wrong expected value) -------------------
    # Must match test-code specific signals before the generic application_bug.
    (
        FailureCategory.TEST_BUG,
        re.compile(
            r"typeerror.*in test_\w|nameerror.*in test_\w"
            r"|attributeerror.*none.*no attribute.*in test"
            r"|wrong.*expected.*in test|assert.*none.*is not.*in test_"
            r"|\btest_\w+.*attributeerror|fixturenotfound",
            re.I,
        ),
        "Test-logic/assertion signal",
    ),
    # -- Application bug (assertion on business state) -----------------------
    (
        FailureCategory.APPLICATION_BUG,
        re.compile(
            r"assertionerror|assert.*status.*code|expected.*200.*got"
            r"|unexpected.*response|wrong.*value|incorrect.*result"
            r"|valueerror|typeerror|runtimeerror|500|internal.*server.*error",
            re.I,
        ),
        "Application behaviour signal",
    ),
]

# Secondary flakiness signals — checked independently.
_FLAKY_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"flaky|intermittent|race.*condition|non.?deterministic", re.I),
    re.compile(r"retry|rerun|attempt \d+ of \d+", re.I),
    re.compile(r"sometimes.*fail|occasionally.*fail|random.*fail", re.I),
]


class FailurePreClassifier:
    """Deterministic pattern-based failure classifier.

    Scans the full failure context (error message + stack trace + pytest
    output) against an ordered rule set.  Returns a ``PreClassification``
    which is injected into the LLM prompt as a hint.
    """

    def classify(self, request: AnalysisRequest) -> PreClassification:
        """Classify *request* deterministically.

        Returns a ``PreClassification`` with the first matching category,
        all matching signal labels, and a heuristic confidence.
        """
        corpus = "\n".join(filter(None, [
            request.error_message,
            request.stack_trace,
            request.pytest_output,
        ]))

        matched_category = FailureCategory.UNKNOWN
        signals: list[str] = []

        for category, pattern, label in _CLASSIFIER_RULES:
            match = pattern.search(corpus)
            if match:
                if matched_category == FailureCategory.UNKNOWN:
                    matched_category = category
                # Collect all matching labels for the evidence list.
                signals.append(f"{label}: matched {match.group(0)!r}")

        # Check for flakiness indicators.
        is_flaky = any(p.search(corpus) for p in _FLAKY_PATTERNS)
        if is_flaky:
            signals.append("Flakiness indicator detected in output")
            if matched_category == FailureCategory.UNKNOWN:
                matched_category = FailureCategory.FLAKY

        # Heuristic confidence: higher when more signals align with one category.
        confidence = 0.5 if matched_category != FailureCategory.UNKNOWN else 0.2
        if len(signals) >= 2:
            confidence = min(confidence + 0.1 * (len(signals) - 1), 0.85)

        return PreClassification(
            category=matched_category,
            signals=signals,
            confidence=round(confidence, 2),
        )


# ===========================================================================
# LLM output schema
# ===========================================================================


_ANALYSIS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": [
        "category",
        "root_cause",
        "evidence",
        "suggested_fix",
        "affected_component",
        "is_flaky",
        "confidence",
    ],
    "properties": {
        "category": {
            "type": "string",
            "enum": _ALL_CATEGORIES,
            "description": "Failure category from the allowed enum values.",
        },
        "root_cause": {
            "type": "string",
            "description": (
                "One paragraph explaining the most likely root cause. "
                "Be specific about what went wrong and why."
            ),
        },
        "evidence": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "List of specific evidence items from the failure output "
                "that support the root-cause conclusion. "
                "Quote exact error messages, line numbers, or stack frames."
            ),
        },
        "suggested_fix": {
            "type": "string",
            "description": (
                "Concrete recommended action for the developer or QA engineer. "
                "Do NOT suggest modifying test source directly — "
                "recommend investigation steps or application fixes."
            ),
        },
        "affected_component": {
            "type": "string",
            "description": (
                "The specific module, class, method, or service most likely "
                "responsible for the failure."
            ),
        },
        "is_flaky": {
            "type": "boolean",
            "description": "True when the failure appears non-deterministic.",
        },
        "confidence": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0,
            "description": "Confidence in the analysis in [0.0, 1.0].",
        },
    },
}


# ===========================================================================
# Prompt builders
# ===========================================================================


def _build_system_prompt() -> str:
    categories_text = "\n".join(f"  - {c}" for c in _ALL_CATEGORIES)
    return textwrap.dedent(f"""
        You are an expert QA engineer specialising in automated test failure analysis.
        Your task is to analyse a test failure and classify its root cause.

        STRICT RULES:
        1. Return ONLY valid JSON matching the provided schema.
        2. Do NOT suggest modifying any source code or test files directly.
        3. Choose the most specific category from the allowed list:
        {categories_text}
        4. Evidence must quote exact strings from the provided failure output.
        5. suggested_fix must be an actionable investigation or remediation step,
           not a code snippet.
        6. confidence must reflect how certain you are (0.0–1.0).
           Use 0.9+ only when the evidence is unambiguous.
        7. If multiple categories apply, choose the root cause (not a symptom).
    """).strip()


def _build_user_prompt(
    request: AnalysisRequest,
    hint: PreClassification,
) -> str:
    # Truncate large inputs to keep the prompt within token limits.
    def _trunc(text: str, limit: int = 3000) -> str:
        if len(text) <= limit:
            return text
        half = limit // 2
        return text[:half] + f"\n... [truncated {len(text) - limit} chars] ...\n" + text[-half:]

    sections: list[str] = []

    sections.append("FAILURE CONTEXT")
    sections.append("=" * 50)
    sections.append(f"Test function: {request.test_function_name or '(unknown)'}")
    sections.append(f"Test result ID: {request.test_result_id}")
    sections.append(f"Test case ID:   {request.test_case_id}")

    if request.error_message:
        sections.append(f"\nERROR MESSAGE:\n{_trunc(request.error_message, 500)}")

    if request.stack_trace:
        sections.append(f"\nSTACK TRACE:\n{_trunc(request.stack_trace, 2000)}")

    if request.pytest_output:
        sections.append(f"\nPYTEST OUTPUT:\n{_trunc(request.pytest_output, 1500)}")

    if request.test_source:
        sections.append(
            f"\nTEST SOURCE (read-only — do NOT modify):\n{_trunc(request.test_source, 1000)}"
        )

    if request.screenshot_path:
        sections.append(f"\nSCREENSHOT: {request.screenshot_path}")

    if request.trace_path:
        sections.append(f"\nPLAYWRIGHT TRACE: {request.trace_path}")

    if request.app_context:
        sections.append(f"\nAPPLICATION CONTEXT:\n{request.app_context}")

    # Pre-classification hint.
    sections.append("\nPRE-CLASSIFICATION HINT (deterministic analysis)")
    sections.append(f"  Preliminary category: {hint.category.value}")
    sections.append(f"  Heuristic confidence: {hint.confidence}")
    if hint.signals:
        sections.append("  Signals detected:")
        for sig in hint.signals:
            sections.append(f"    - {sig}")
    sections.append("  Note: You may override this if your analysis disagrees.")

    sections.append(
        "\nINSTRUCTIONS:\n"
        "1. Review all evidence above.\n"
        "2. Identify the single most likely root cause.\n"
        "3. Select the most specific category.\n"
        "4. Quote exact evidence from the failure output.\n"
        "5. Propose a concrete investigation or fix action.\n"
        "6. Assign a confidence score reflecting how certain you are."
    )

    return "\n".join(sections)


# ===========================================================================
# LLM response parser
# ===========================================================================


def _parse_analysis_response(
    raw_text: str,
    structured: dict[str, Any] | None,
) -> dict[str, Any]:
    """Extract the analysis dict from the LLM response."""
    if structured and isinstance(structured, dict) and "category" in structured:
        return structured

    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)

    try:
        data = json.loads(text)
        if isinstance(data, dict) and "category" in data:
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
                if isinstance(data, dict) and "category" in data:
                    return data
                break
            except json.JSONDecodeError:
                continue

    logger.warning("Could not parse analysis response (len=%d)", len(raw_text))
    return {}


# ===========================================================================
# Domain object assembler
# ===========================================================================


def _assemble_analysis(
    request: AnalysisRequest,
    hint: PreClassification,
    llm_dict: dict[str, Any],
    model_name: str,
) -> FailureAnalysis:
    """Build a ``FailureAnalysis`` from LLM output with pre-classifier fallback.

    When the LLM returns an empty or unparseable response, the pre-classifier
    result is used as a safe fallback so the pipeline never returns ``None``.
    """
    # Resolve category — LLM wins if it returned a valid value.
    raw_category = str(llm_dict.get("category", "")).lower().strip()
    valid_values = {c.value for c in FailureCategory}
    if raw_category in valid_values:
        category = FailureCategory(raw_category)
    else:
        category = hint.category  # fall back to pre-classifier

    # Confidence — take LLM value when available, otherwise use heuristic.
    raw_confidence = llm_dict.get("confidence")
    try:
        confidence = float(raw_confidence)
        confidence = max(0.0, min(1.0, confidence))
    except (TypeError, ValueError):
        confidence = hint.confidence

    # Evidence — merge LLM evidence with pre-classifier signals.
    llm_evidence: list[str] = [
        str(e) for e in llm_dict.get("evidence", []) if e
    ]
    combined_evidence = llm_evidence + [
        s for s in hint.signals if s not in llm_evidence
    ]

    # Flakiness — LLM overrides pre-classifier on this flag.
    is_flaky_raw = llm_dict.get("is_flaky")
    if isinstance(is_flaky_raw, bool):
        is_flaky = is_flaky_raw
    else:
        is_flaky = any(p.search("\n".join(hint.signals)) for p in _FLAKY_PATTERNS)

    return FailureAnalysis(
        test_result_id=request.test_result_id,
        test_case_id=request.test_case_id,
        category=category,
        root_cause=str(llm_dict.get("root_cause", hint.signals[0] if hint.signals else "")),
        evidence=combined_evidence,
        suggested_fix=str(llm_dict.get("suggested_fix", "")),
        affected_component=str(llm_dict.get("affected_component", "")),
        is_flaky=is_flaky,
        confidence=round(confidence, 3),
        analyzer_name=_AGENT_NAME,
        model_name=model_name,
    )


# ===========================================================================
# Main agent
# ===========================================================================


class FailureAnalyzerAgent:
    """Analyses test failures and produces structured ``FailureAnalysis`` objects.

    The agent:
    1. Runs a deterministic pre-classifier over the failure text.
    2. Builds a structured prompt with the full context + pre-classification hint.
    3. Calls the LLM for deep root-cause analysis.
    4. Assembles and returns a ``FailureAnalysis`` domain object.

    The agent is strictly **read-only** — it never writes to source files,
    test files, or any artefact.  ``test_source`` in the request is consumed
    as context only.

    Args:
        provider:      Any ``LLMProviderProtocol``-compliant object.
        pre_classifier: Optional ``FailurePreClassifier`` (default constructed
                        if not supplied).
    """

    def __init__(
        self,
        provider: LLMProviderProtocol,
        pre_classifier: FailurePreClassifier | None = None,
    ) -> None:
        if not isinstance(provider, LLMProviderProtocol):
            raise TypeError(
                f"provider must satisfy LLMProviderProtocol, got {type(provider).__name__}"
            )
        self._provider = provider
        self._pre_classifier = pre_classifier or FailurePreClassifier()
        self._log = get_logger("agents.failure_analyzer")

    def analyse(self, request: AnalysisRequest) -> FailureAnalysis:
        """Analyse one test failure and return a ``FailureAnalysis``.

        Args:
            request: A fully-populated ``AnalysisRequest``.

        Returns:
            A validated ``FailureAnalysis`` domain object.  The agent never
            raises on LLM failure — it falls back to the pre-classifier result.
        """
        self._log.info(
            "Analysing failure: test_result=%r test_case=%r",
            request.test_result_id,
            request.test_case_id,
        )

        # Phase 1 — deterministic pre-classification.
        hint = self._pre_classifier.classify(request)
        self._log.debug(
            "Pre-classification: category=%s confidence=%.2f signals=%d",
            hint.category.value,
            hint.confidence,
            len(hint.signals),
        )

        # Phase 2 — LLM analysis.
        system_msg = LLMMessage.system(_build_system_prompt())
        user_msg = LLMMessage.user(_build_user_prompt(request, hint))

        llm_request = LLMRequest(
            messages=[system_msg, user_msg],
            output_schema=_ANALYSIS_SCHEMA,
            temperature=request.temperature,
        )

        response = self._provider.generate(llm_request)
        llm_dict = _parse_analysis_response(response.content, response.structured_output)

        model_name = response.model or self._provider.model
        analysis = _assemble_analysis(request, hint, llm_dict, model_name)

        self._log.info(
            "Analysis complete: category=%s confidence=%.2f flaky=%s",
            analysis.category.value,
            analysis.confidence,
            analysis.is_flaky,
        )
        return analysis
