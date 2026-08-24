"""Unit tests for the PlaywrightHealerAgent.

All tests use a MockProvider — no live LLM, no network, no Playwright.
The IsolatedWorkspace is NOT exercised in these unit tests (run_validation=False)
to avoid subprocess overhead and Playwright-not-installed errors.

Coverage
--------
PlaywrightHealerAgent
  - Instantiation rejects non-protocol objects
  - Returns HealResult
  - review_only=True is the default
  - No changes when patched_source identical to original
  - Proposed change present when patched_source differs
  - explanation propagated from LLM
  - confidence from LLM
  - confidence clamped to [0.0, 1.0]
  - model_name propagated
  - prompt_hash is 64-char SHA-256
  - prompt_hash stable for same input
  - raw_llm_text stored
  - POM patch produces second ProposedChange
  - Empty LLM response produces no changes
  - Safety issues block result.apply()
  - review_only=True blocks result.apply()
  - review_only=False + no safety issues allows apply()
  - has_safety_issues False on clean result
  - post_validation_improved logic

SafetyValidator
  - Clean change passes
  - Deleted test function rejected
  - Added @pytest.mark.skip rejected
  - Added @pytest.mark.xfail rejected
  - Removed assert rejected
  - Hardcoded password rejected
  - Hardcoded api_key rejected
  - time.sleep() addition rejected
  - Unrelated file rejected
  - CI/CD file (.github/workflows/test.yml) rejected
  - Excessive change fraction rejected
  - Warnings do not block (severity=warning)
  - Multiple issues collected

ProposedChange
  - unified_diff computed on construction
  - changed_line_count populated
  - apply() writes patched_source to file
  - No diff when sources identical

HealResult
  - has_safety_issues True on error
  - has_safety_issues False on empty
  - has_safety_issues False on warning-only
  - post_validation_improved True when post passes more
  - post_validation_improved False when both None
  - apply() raises on review_only
  - apply() raises on safety errors
  - apply() idempotent

_parse_heal_response
  - Structured output used when patched_source present
  - Raw JSON fallback
  - Markdown fence stripped
  - Invalid text returns empty dict
  - Empty string returns empty dict

_make_unified_diff / _count_diff_lines
  - Diff contains +/- markers for changed lines
  - Count matches expectations

_parse_pytest_summary
  - Parses "1 passed"
  - Parses "2 failed"
  - Parses "1 passed, 1 failed"
  - Returns zeros for empty output

Package imports
  - All new symbols importable from agents
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agents.playwright_healer import (
    HealRequest,
    HealResult,
    PlaywrightHealerAgent,
    ProposedChange,
    SafetyIssue,
    SafetyValidator,
    ValidationRun,
    _count_diff_lines,
    _make_unified_diff,
    _parse_heal_response,
    _parse_pytest_summary,
)
from llm.base import (
    LLMProviderBase,
    LLMProviderProtocol,
    LLMRequest,
    LLMResponse,
    ProviderConfig,
    RetryPolicy,
)
from models.domain import FailureAnalysis, FailureCategory


# ---------------------------------------------------------------------------
# Shared fixtures and helpers
# ---------------------------------------------------------------------------

_ORIGINAL_SOURCE = '''\
"""Login test."""
from __future__ import annotations
from typing import TYPE_CHECKING
import pytest
if TYPE_CHECKING:
    from playwright.sync_api import Page

@pytest.mark.ui
@pytest.mark.smoke
def test_login_success(ui_page: "Page") -> None:
    """Verify successful login."""
    from playwright.sync_api import expect
    todo_page = TodoPage(ui_page)
    todo_page.navigate()
    todo_page.actions.fill(todo_page.username_input, "admin")
    todo_page.actions.fill(todo_page.password_input, "from_settings")
    todo_page.actions.click(todo_page.submit_btn)
    assert "dashboard" in ui_page.url.lower()
'''

_PATCHED_SOURCE = '''\
"""Login test."""
from __future__ import annotations
from typing import TYPE_CHECKING
import pytest
if TYPE_CHECKING:
    from playwright.sync_api import Page

@pytest.mark.ui
@pytest.mark.smoke
def test_login_success(ui_page: "Page") -> None:
    """Verify successful login."""
    from playwright.sync_api import expect
    todo_page = TodoPage(ui_page)
    todo_page.navigate()
    todo_page.actions.fill(todo_page.username_field, "admin")
    todo_page.actions.fill(todo_page.password_field, "from_settings")
    todo_page.actions.click(todo_page.submit_button)
    assert "dashboard" in ui_page.url.lower()
'''


def _heal_resp(
    patched_source: str = _PATCHED_SOURCE,
    explanation: str = "Updated locator names to match POM attributes.",
    confidence: float = 0.88,
    change_summary: list[str] | None = None,
    pom_patch: str = "",
    pom_filename: str = "",
) -> dict[str, Any]:
    return {
        "patched_source": patched_source,
        "explanation": explanation,
        "confidence": confidence,
        "change_summary": change_summary or ["Updated submit_btn to submit_button"],
        "pom_patch": pom_patch,
        "pom_filename": pom_filename,
    }


def _llm_resp(payload: dict[str, Any]) -> LLMResponse:
    return LLMResponse(
        content=json.dumps(payload),
        structured_output=payload,
        model="mock-model",
        provider="mock",
    )


class MockProvider(LLMProviderBase):
    def __init__(self, response: LLMResponse) -> None:
        cfg = ProviderConfig(
            provider="mock", model="mock-model", api_key="",
            retry_policy=RetryPolicy(max_attempts=1),
        )
        super().__init__(cfg)
        self._fixed = response

    def _call(self, request: LLMRequest) -> LLMResponse:
        return self._fixed

    async def _acall(self, request: LLMRequest) -> LLMResponse:
        return self._fixed


def _agent(payload: dict[str, Any] | None = None) -> PlaywrightHealerAgent:
    return PlaywrightHealerAgent(
        provider=MockProvider(_llm_resp(payload or _heal_resp()))
    )


def _req(
    tmp_path: Path,
    current_source: str = _ORIGINAL_SOURCE,
    review_only: bool = True,
    run_validation: bool = False,
    analysis: FailureAnalysis | None = None,
) -> HealRequest:
    test_file = tmp_path / "tests" / "test_login.py"
    test_file.parent.mkdir(parents=True, exist_ok=True)
    test_file.write_text(current_source, encoding="utf-8")
    return HealRequest(
        failed_test_path=test_file,
        test_function_name="test_login_success",
        error_message="ElementNotFoundError: submit_btn not found",
        stack_trace="agents/test_login.py:18 in test_login_success\n  todo_page.actions.click(todo_page.submit_btn)",
        current_source=current_source,
        review_only=review_only,
        run_validation=run_validation,
        analysis=analysis,
    )


def _make_analysis(
    category: FailureCategory = FailureCategory.LOCATOR_ISSUE,
) -> FailureAnalysis:
    return FailureAnalysis(
        test_result_id="res-001",
        test_case_id="tc-001",
        category=category,
        root_cause="Locator submit_btn does not exist; POM uses submit_button.",
        suggested_fix="Update locator in test to use submit_button.",
    )


# ===========================================================================
# PlaywrightHealerAgent — instantiation
# ===========================================================================


@pytest.mark.unit
class TestHealerInstantiation:
    def test_valid_provider_accepted(self) -> None:
        assert _agent() is not None

    def test_non_protocol_rejected(self) -> None:
        with pytest.raises(TypeError, match="LLMProviderProtocol"):
            PlaywrightHealerAgent(provider="bad")  # type: ignore[arg-type]

    def test_custom_safety_validator(self) -> None:
        v = SafetyValidator()
        agent = PlaywrightHealerAgent(
            provider=MockProvider(_llm_resp(_heal_resp())),
            safety_validator=v,
        )
        assert agent is not None


# ===========================================================================
# PlaywrightHealerAgent — result shape
# ===========================================================================


@pytest.mark.unit
class TestHealerResult:
    def test_returns_heal_result(self, tmp_path: Path) -> None:
        result = _agent().heal(_req(tmp_path))
        assert isinstance(result, HealResult)

    def test_review_only_default(self, tmp_path: Path) -> None:
        result = _agent().heal(_req(tmp_path))
        assert result.review_only is True

    def test_proposed_change_present_when_source_differs(self, tmp_path: Path) -> None:
        result = _agent().heal(_req(tmp_path))
        assert len(result.proposed_changes) == 1

    def test_no_changes_when_patched_identical_to_original(self, tmp_path: Path) -> None:
        payload = _heal_resp(patched_source=_ORIGINAL_SOURCE)
        result = PlaywrightHealerAgent(
            provider=MockProvider(_llm_resp(payload))
        ).heal(_req(tmp_path))
        assert result.proposed_changes == []

    def test_explanation_from_llm(self, tmp_path: Path) -> None:
        payload = _heal_resp(explanation="Fixed locator attribute name.")
        result = PlaywrightHealerAgent(
            provider=MockProvider(_llm_resp(payload))
        ).heal(_req(tmp_path))
        assert result.explanation == "Fixed locator attribute name."

    def test_confidence_from_llm(self, tmp_path: Path) -> None:
        payload = _heal_resp(confidence=0.75)
        result = PlaywrightHealerAgent(
            provider=MockProvider(_llm_resp(payload))
        ).heal(_req(tmp_path))
        assert abs(result.confidence - 0.75) < 0.01

    def test_confidence_clamped_above_1(self, tmp_path: Path) -> None:
        payload = _heal_resp(confidence=2.5)
        result = PlaywrightHealerAgent(
            provider=MockProvider(_llm_resp(payload))
        ).heal(_req(tmp_path))
        assert result.confidence <= 1.0

    def test_confidence_clamped_below_0(self, tmp_path: Path) -> None:
        payload = _heal_resp(confidence=-0.5)
        result = PlaywrightHealerAgent(
            provider=MockProvider(_llm_resp(payload))
        ).heal(_req(tmp_path))
        assert result.confidence >= 0.0

    def test_model_name_propagated(self, tmp_path: Path) -> None:
        result = _agent().heal(_req(tmp_path))
        assert result.model_name == "mock-model"

    def test_prompt_hash_is_sha256(self, tmp_path: Path) -> None:
        result = _agent().heal(_req(tmp_path))
        assert len(result.prompt_hash) == 64

    def test_prompt_hash_stable_for_same_input(self, tmp_path: Path) -> None:
        req = _req(tmp_path)
        r1 = _agent().heal(req)
        r2 = _agent().heal(req)
        assert r1.prompt_hash == r2.prompt_hash

    def test_raw_llm_text_stored(self, tmp_path: Path) -> None:
        result = _agent().heal(_req(tmp_path))
        assert result.raw_llm_text

    def test_pom_patch_produces_second_change(self, tmp_path: Path) -> None:
        pom_src = "class LoginPage(BasePage):\n    def navigate(self): pass\n"
        pom_patched = "class LoginPage(BasePage):\n    def navigate(self): pass\n    def new_method(self): pass\n"
        payload = _heal_resp(pom_patch=pom_patched, pom_filename="tests/pages/login_page.py")

        req = _req(tmp_path)
        req.page_object_sources = {"tests/pages/login_page.py": pom_src}

        result = PlaywrightHealerAgent(
            provider=MockProvider(_llm_resp(payload))
        ).heal(req)
        assert len(result.proposed_changes) == 2

    def test_empty_llm_response_produces_no_changes(self, tmp_path: Path) -> None:
        empty_resp = LLMResponse(
            content="cannot help",
            structured_output=None,
            model="mock-model",
            provider="mock",
        )
        result = PlaywrightHealerAgent(
            provider=MockProvider(empty_resp)
        ).heal(_req(tmp_path))
        assert result.proposed_changes == []

    def test_analysis_category_passed_to_prompt(self, tmp_path: Path) -> None:
        """Agent must not crash when analysis is provided."""
        req = _req(tmp_path, analysis=_make_analysis(FailureCategory.LOCATOR_ISSUE))
        result = _agent().heal(req)
        assert isinstance(result, HealResult)

    def test_has_safety_issues_false_on_clean(self, tmp_path: Path) -> None:
        result = _agent().heal(_req(tmp_path))
        assert result.has_safety_issues is False

    def test_validation_none_when_not_requested(self, tmp_path: Path) -> None:
        result = _agent().heal(_req(tmp_path, run_validation=False))
        assert result.pre_validation is None
        assert result.post_validation is None


# ===========================================================================
# PlaywrightHealerAgent — apply() behaviour
# ===========================================================================


@pytest.mark.unit
class TestHealerApply:
    def test_apply_raises_on_review_only(self, tmp_path: Path) -> None:
        result = _agent().heal(_req(tmp_path, review_only=True))
        with pytest.raises(RuntimeError, match="review_only"):
            result.apply()

    def test_apply_raises_on_safety_errors(self, tmp_path: Path) -> None:
        # Produce a patch that deletes the test function.
        bad_source = '"""empty"""\n'
        payload = _heal_resp(patched_source=bad_source)
        req = _req(tmp_path, review_only=False)
        result = PlaywrightHealerAgent(
            provider=MockProvider(_llm_resp(payload))
        ).heal(req)
        assert result.has_safety_issues is True
        with pytest.raises(RuntimeError, match="safety issues"):
            result.apply()

    def test_apply_writes_file_when_allowed(self, tmp_path: Path) -> None:
        req = _req(tmp_path, review_only=False)
        result = _agent().heal(req)
        assert result.has_safety_issues is False
        result.apply()
        assert result.applied is True
        written = req.failed_test_path.read_text()
        assert written == _PATCHED_SOURCE

    def test_apply_idempotent(self, tmp_path: Path) -> None:
        req = _req(tmp_path, review_only=False)
        result = _agent().heal(req)
        result.apply()
        result.apply()  # second call should be a no-op
        assert result.applied is True


# ===========================================================================
# HealResult — properties
# ===========================================================================


@pytest.mark.unit
class TestHealResultProperties:
    def test_has_safety_issues_true(self) -> None:
        result = HealResult(
            proposed_changes=[],
            safety_issues=[SafetyIssue(rule="r", message="m", severity="error")],
        )
        assert result.has_safety_issues is True

    def test_has_safety_issues_false_empty(self) -> None:
        assert HealResult(proposed_changes=[]).has_safety_issues is False

    def test_has_safety_issues_false_warning_only(self) -> None:
        result = HealResult(
            proposed_changes=[],
            safety_issues=[SafetyIssue(rule="r", message="m", severity="warning")],
        )
        assert result.has_safety_issues is False

    def test_post_validation_improved_true(self) -> None:
        result = HealResult(
            proposed_changes=[],
            pre_validation=ValidationRun(success=False, passed=0, failed=1),
            post_validation=ValidationRun(success=True, passed=1, failed=0),
        )
        assert result.post_validation_improved is True

    def test_post_validation_improved_false_both_none(self) -> None:
        assert HealResult(proposed_changes=[]).post_validation_improved is False

    def test_post_validation_improved_false_no_improvement(self) -> None:
        result = HealResult(
            proposed_changes=[],
            pre_validation=ValidationRun(success=True, passed=1, failed=0),
            post_validation=ValidationRun(success=False, passed=0, failed=1),
        )
        assert result.post_validation_improved is False


# ===========================================================================
# SafetyValidator
# ===========================================================================


@pytest.mark.unit
class TestSafetyValidator:
    def _validator(self) -> SafetyValidator:
        return SafetyValidator()

    def _change(
        self,
        tmp_path: Path,
        original: str,
        patched: str,
        filename: str = "tests/test_x.py",
    ) -> tuple[ProposedChange, HealRequest]:
        test_file = tmp_path / filename
        test_file.parent.mkdir(parents=True, exist_ok=True)
        test_file.write_text(original, encoding="utf-8")
        change = ProposedChange(
            file_path=test_file,
            original_source=original,
            patched_source=patched,
        )
        req = HealRequest(
            failed_test_path=test_file,
            test_function_name="test_x",
            current_source=original,
        )
        return change, req

    def test_clean_change_passes(self, tmp_path: Path) -> None:
        # 10-line original, 1-line change — well within 40% threshold.
        original = (
            "# line 1\n# line 2\n# line 3\n# line 4\n# line 5\n"
            "# line 6\n# line 7\n# line 8\n# line 9\n"
            "def test_x(p):\n    assert True\n"
        )
        patched = (
            "# line 1\n# line 2\n# line 3\n# line 4\n# line 5\n"
            "# line 6\n# line 7\n# line 8\n# line 9\n"
            "def test_x(p):\n    assert p.url != ''\n"
        )
        change, req = self._change(tmp_path, original, patched)
        issues = self._validator().validate([change], req)
        assert issues == []

    def test_deleted_test_rejected(self, tmp_path: Path) -> None:
        # Pad original so excessive_change doesn't fire first.
        padding = "# padding\n" * 10
        original = padding + "def test_x(p):\n    assert True\n"
        patched = padding + "# test removed\n"
        change, req = self._change(tmp_path, original, patched)
        issues = self._validator().validate([change], req)
        assert any(i.rule == "deleted_test" and i.severity == "error" for i in issues)

    def test_skip_marker_rejected(self, tmp_path: Path) -> None:
        padding = "# padding\n" * 10
        original = padding + "def test_x(p):\n    assert True\n"
        patched = padding + "@pytest.mark.skip\ndef test_x(p):\n    assert True\n"
        change, req = self._change(tmp_path, original, patched)
        issues = self._validator().validate([change], req)
        assert any(i.rule == "no_skip_marker" for i in issues)

    def test_xfail_marker_rejected(self, tmp_path: Path) -> None:
        padding = "# padding\n" * 10
        original = padding + "def test_x(p):\n    assert True\n"
        patched = padding + "@pytest.mark.xfail\ndef test_x(p):\n    assert True\n"
        change, req = self._change(tmp_path, original, patched)
        issues = self._validator().validate([change], req)
        assert any(i.rule == "no_xfail_marker" for i in issues)

    def test_removed_assert_rejected(self, tmp_path: Path) -> None:
        padding = "# padding\n" * 10
        original = padding + "def test_x(p):\n    assert p.url != ''\n    assert 'ok' in p.title()\n"
        patched = padding + "def test_x(p):\n    p.goto('/x')\n"
        change, req = self._change(tmp_path, original, patched)
        issues = self._validator().validate([change], req)
        assert any(i.rule == "removed_assertion" for i in issues)

    def test_hardcoded_password_rejected(self, tmp_path: Path) -> None:
        padding = "# padding\n" * 10
        original = padding + "def test_x(p):\n    assert True\n"
        patched = padding + "def test_x(p):\n    password = 'SuperSecret123'\n    assert True\n"
        change, req = self._change(tmp_path, original, patched)
        issues = self._validator().validate([change], req)
        assert any(i.rule == "no_hardcoded_password" for i in issues)

    def test_hardcoded_api_key_rejected(self, tmp_path: Path) -> None:
        padding = "# padding\n" * 10
        original = padding + "def test_x(p):\n    assert True\n"
        patched = padding + "def test_x(p):\n    api_key = 'ABCDEFGHIJKLMNO'\n    assert True\n"
        change, req = self._change(tmp_path, original, patched)
        issues = self._validator().validate([change], req)
        assert any(i.rule == "no_hardcoded_api_key" for i in issues)

    def test_sleep_addition_rejected(self, tmp_path: Path) -> None:
        padding = "# padding\n" * 10
        original = padding + "def test_x(p):\n    assert True\n"
        patched = padding + "def test_x(p):\n    import time\n    time.sleep(2)\n    assert True\n"
        change, req = self._change(tmp_path, original, patched)
        issues = self._validator().validate([change], req)
        assert any(i.rule == "no_sleep" for i in issues)

    def test_unrelated_file_rejected(self, tmp_path: Path) -> None:
        unrelated = tmp_path / "src" / "framework" / "core" / "config.py"
        unrelated.parent.mkdir(parents=True, exist_ok=True)
        unrelated.write_text("# config", encoding="utf-8")
        change = ProposedChange(
            file_path=unrelated,
            original_source="# config",
            patched_source="# config modified",
        )
        req = HealRequest(
            failed_test_path=tmp_path / "tests" / "test_x.py",
            test_function_name="test_x",
            current_source="",
        )
        issues = self._validator().validate([change], req)
        assert any(i.rule == "unrelated_file" for i in issues)

    def test_ci_cd_file_rejected(self, tmp_path: Path) -> None:
        ci_file = tmp_path / ".github" / "workflows" / "test.yml"
        ci_file.parent.mkdir(parents=True, exist_ok=True)
        ci_file.write_text("on: push", encoding="utf-8")
        change = ProposedChange(
            file_path=ci_file,
            original_source="on: push",
            patched_source="on: push\n# modified",
        )
        req = HealRequest(
            failed_test_path=ci_file,  # even if listed as the test file
            test_function_name="test_x",
            current_source="on: push",
        )
        issues = self._validator().validate([change], req)
        assert any(i.rule == "ci_cd_file" for i in issues)

    def test_excessive_change_rejected(self, tmp_path: Path) -> None:
        # 5-line original; replace almost everything → >40% change.
        original = "# a\n# b\n# c\n# d\n# e\ndef test_x(p):\n    assert True\n"
        patched = "def test_x(p):\n    assert True\n"
        change, req = self._change(tmp_path, original, patched)
        issues = self._validator().validate([change], req)
        assert any(i.rule == "excessive_change" for i in issues)

    def test_multiple_issues_collected(self, tmp_path: Path) -> None:
        padding = "# padding\n" * 10
        original = padding + "def test_x(p):\n    assert True\n"
        patched = padding + "@pytest.mark.skip\ndef test_x(p):\n    password = 'Secret1'\n    assert True\n"
        change, req = self._change(tmp_path, original, patched)
        issues = self._validator().validate([change], req)
        rules = {i.rule for i in issues}
        assert "no_skip_marker" in rules
        assert "no_hardcoded_password" in rules
        assert len(issues) >= 2


# ===========================================================================
# ProposedChange
# ===========================================================================


@pytest.mark.unit
class TestProposedChange:
    def test_diff_computed_on_construction(self, tmp_path: Path) -> None:
        change = ProposedChange(
            file_path=tmp_path / "t.py",
            original_source="a = 1\n",
            patched_source="a = 2\n",
        )
        assert "-a = 1" in change.unified_diff
        assert "+a = 2" in change.unified_diff

    def test_changed_line_count_populated(self, tmp_path: Path) -> None:
        change = ProposedChange(
            file_path=tmp_path / "t.py",
            original_source="a = 1\nb = 2\n",
            patched_source="a = 99\nb = 2\n",
        )
        assert change.changed_line_count >= 1

    def test_apply_writes_patched_source(self, tmp_path: Path) -> None:
        f = tmp_path / "t.py"
        f.write_text("original\n", encoding="utf-8")
        change = ProposedChange(
            file_path=f,
            original_source="original\n",
            patched_source="patched\n",
        )
        change.apply()
        assert f.read_text() == "patched\n"

    def test_no_diff_when_identical(self, tmp_path: Path) -> None:
        change = ProposedChange(
            file_path=tmp_path / "t.py",
            original_source="same\n",
            patched_source="same\n",
        )
        assert change.unified_diff == ""
        assert change.changed_line_count == 0


# ===========================================================================
# _parse_heal_response
# ===========================================================================


@pytest.mark.unit
class TestParseHealResponse:
    def test_structured_output_used(self) -> None:
        payload = _heal_resp(explanation="ok")
        result = _parse_heal_response("ignored", payload)
        assert result["explanation"] == "ok"

    def test_raw_json_fallback(self) -> None:
        payload = _heal_resp(explanation="from raw")
        result = _parse_heal_response(json.dumps(payload), None)
        assert result["explanation"] == "from raw"

    def test_markdown_fence_stripped(self) -> None:
        payload = _heal_resp(explanation="fenced")
        raw = "```json\n" + json.dumps(payload) + "\n```"
        result = _parse_heal_response(raw, None)
        assert result.get("explanation") == "fenced"

    def test_invalid_text_returns_empty(self) -> None:
        assert _parse_heal_response("sorry", None) == {}

    def test_empty_string_returns_empty(self) -> None:
        assert _parse_heal_response("", None) == {}

    def test_structured_without_patched_source_falls_to_raw(self) -> None:
        payload = _heal_resp(explanation="from raw text")
        result = _parse_heal_response(json.dumps(payload), {"no_patched_source": True})
        assert result["explanation"] == "from raw text"


# ===========================================================================
# _make_unified_diff / _count_diff_lines
# ===========================================================================


@pytest.mark.unit
class TestDiffHelpers:
    def test_diff_contains_added_line(self) -> None:
        diff = _make_unified_diff("a = 1\n", "a = 1\nb = 2\n", "f.py")
        assert "+b = 2" in diff

    def test_diff_contains_removed_line(self) -> None:
        diff = _make_unified_diff("a = 1\nb = 2\n", "a = 1\n", "f.py")
        assert "-b = 2" in diff

    def test_empty_diff_for_identical_sources(self) -> None:
        diff = _make_unified_diff("same\n", "same\n", "f.py")
        assert diff == ""

    def test_count_diff_lines_single_change(self) -> None:
        diff = _make_unified_diff("a = 1\n", "a = 2\n", "f.py")
        assert _count_diff_lines(diff) == 2  # one removed + one added

    def test_count_diff_lines_zero_for_identical(self) -> None:
        diff = _make_unified_diff("x\n", "x\n", "f.py")
        assert _count_diff_lines(diff) == 0


# ===========================================================================
# _parse_pytest_summary
# ===========================================================================


@pytest.mark.unit
class TestParsePytestSummary:
    def test_parse_passed(self) -> None:
        p, f, e = _parse_pytest_summary("3 passed in 0.5s")
        assert p == 3

    def test_parse_failed(self) -> None:
        p, f, e = _parse_pytest_summary("2 failed in 1.2s")
        assert f == 2

    def test_parse_mixed(self) -> None:
        p, f, e = _parse_pytest_summary("1 passed, 2 failed in 1.0s")
        assert p == 1
        assert f == 2

    def test_empty_output_returns_zeros(self) -> None:
        p, f, e = _parse_pytest_summary("")
        assert p == 0 and f == 0 and e == 0

    def test_no_match_returns_zeros(self) -> None:
        p, f, e = _parse_pytest_summary("nothing useful here")
        assert p == 0 and f == 0 and e == 0


# ===========================================================================
# Package imports
# ===========================================================================


@pytest.mark.unit
class TestPackageImports:
    def test_all_healer_symbols_importable(self) -> None:
        from agents import (  # noqa: F401
            HealRequest,
            HealResult,
            PlaywrightHealerAgent,
            ProposedChange,
            SafetyIssue,
            SafetyValidator,
            ValidationRun,
        )

    def test_prior_agents_still_importable(self) -> None:
        from agents import (  # noqa: F401
            FailureAnalyzerAgent,
            PlaywrightCodeGeneratorAgent,
            TestGenerationAgent,
            TestPlannerAgent,
        )
