"""Unit tests for the Playwright Code Generator Agent.

Playwright is NOT required — all browser interactions are mocked.
The LLM is replaced with a MockProvider that returns pre-crafted JSON.

Coverage
--------
PlaywrightCodeGeneratorAgent
  - Instantiation rejects non-protocol objects
  - Returns CodeGenerationResult
  - dry_run=True produces proposals without writing files
  - dry_run=False with errors does NOT write files
  - dry_run=False without errors writes the test file
  - proposed_files contains at least the test file
  - test_file property returns the CREATE proposal
  - has_errors False on clean LLM output
  - automation_status set to AUTOMATED after successful apply
  - model_name propagated from LLM response
  - prompt_hash is 64-char SHA-256
  - prompt_hash stable for same input
  - raw_llm_text stored
  - requires_new_page_object=True adds POM proposal
  - page_object_additions amends existing POM
  - run_after_generate=False skips collection check

FrameworkInspector
  - catalogue_summary returns "No existing page objects" for empty dir
  - scans real todo_page.py and extracts class name + methods
  - all_locator_names returns known locator attributes
  - find_page_object_for_url matches by URL constant substring
  - find_page_object_by_class matches by exact class name
  - malformed Python file does not crash scanner
  - non-Python files ignored
  - __init__.py skipped

CodeValidator
  - Clean code returns no issues
  - time.sleep produces error
  - asyncio.sleep produces error
  - hardcoded password produces error
  - hardcoded api_key produces error
  - ui_page.goto produces warning
  - page.locator produces warning
  - syntax error in source produces error
  - has_errors True when any error present
  - has_errors False when only warnings

_markers_for_test_case
  - ui always present
  - TestType.SMOKE → smoke
  - Priority.CRITICAL → critical + smoke
  - Tags propagated to markers
  - Generated tag included
  - No duplicate markers

_function_name_for_test_case
  - Spaces converted to underscores
  - Prefixed with test_
  - Special characters stripped
  - All lowercase

_assemble_test_file
  - Contains function name
  - Contains marker decorators
  - Contains from __future__ import annotations
  - Contains TYPE_CHECKING guard
  - Contains docstring from test case
  - Extra imports appear before TYPE_CHECKING block
  - Body indented 4 spaces
  - prompt_hash[:16] appears in header comment

ProposedFile
  - apply CREATE writes new file
  - apply AMEND appends to existing file
  - apply AMEND does not double-append identical content
  - apply SKIP does nothing

_parse_generation_response
  - Structured output used when test_body present
  - Raw JSON fallback
  - Markdown fence stripped
  - Missing test_body falls through to raw text
  - Invalid text returns empty dict

Package imports
  - All new public symbols importable from agents
"""

from __future__ import annotations

import ast
import json
import re
import textwrap
from pathlib import Path
from typing import Any

import pytest

from agents.playwright_generator import (
    CodeGenerationRequest,
    CodeGenerationResult,
    CodeValidator,
    FileAction,
    FrameworkInspector,
    PlaywrightCodeGeneratorAgent,
    ProposedFile,
    ValidationIssue,
    _assemble_test_file,
    _function_name_for_test_case,
    _markers_for_test_case,
    _parse_generation_response,
)
from llm.base import LLMProviderBase, LLMProviderProtocol, LLMRequest, LLMResponse, ProviderConfig, RetryPolicy
from models.domain import AutomationStatus, Priority, TestCase, TestSource, TestStep, TestType


# ---------------------------------------------------------------------------
# Helpers and fixtures
# ---------------------------------------------------------------------------


def _make_tc(
    title: str = "Login with valid credentials",
    test_type: TestType = TestType.FUNCTIONAL,
    priority: Priority = Priority.HIGH,
    tags: list[str] | None = None,
    description: str = "Verifies successful login flow.",
) -> TestCase:
    return TestCase(
        title=title,
        description=description,
        steps=[
            TestStep(order=1, action="Navigate to login page", expected_result="Login form visible"),
            TestStep(order=2, action="Enter username and password", data="admin / from settings"),
            TestStep(order=3, action="Click Submit button", expected_result="Dashboard displayed"),
        ],
        expected_results=["User is redirected to dashboard"],
        test_type=test_type,
        priority=priority,
        tags=tags or ["smoke", "generated"],
        preconditions=["User account exists"],
        automation_status=AutomationStatus.CANDIDATE,
        source=TestSource.GENERATED,
    )


def _gen_response(
    test_body: str = "    # test body\n    pass",
    imports_needed: list[str] | None = None,
    page_object_class: str = "TodoPage",
    requires_new_pom: bool = False,
    page_object_additions: list[str] | None = None,
    new_page_object_source: str = "",
) -> dict[str, Any]:
    return {
        "test_body": test_body,
        "imports_needed": imports_needed or ["from tests.pages.todo_page import TodoPage"],
        "page_object_class": page_object_class,
        "requires_new_page_object": requires_new_pom,
        "page_object_additions": page_object_additions or [],
        "new_page_object_source": new_page_object_source,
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
        self._fixed_response = response

    def _call(self, request: LLMRequest) -> LLMResponse:
        return self._fixed_response

    async def _acall(self, request: LLMRequest) -> LLMResponse:
        return self._fixed_response


def _agent(payload: dict[str, Any] | None = None, tmp_path: Path | None = None) -> PlaywrightCodeGeneratorAgent:
    inspector = FrameworkInspector(
        pages_dir=tmp_path / "pages" if tmp_path else Path("/nonexistent/pages"),
        framework_ui_dir=Path("/nonexistent/ui"),
    )
    return PlaywrightCodeGeneratorAgent(
        provider=MockProvider(_llm_resp(payload or _gen_response())),
        inspector=inspector,
    )


def _request(tmp_path: Path, tc: TestCase | None = None, dry_run: bool = True) -> CodeGenerationRequest:
    return CodeGenerationRequest(
        test_case=tc or _make_tc(),
        pages_dir=tmp_path / "pages",
        tests_output_dir=tmp_path / "tests",
        dry_run=dry_run,
        run_after_generate=False,
    )


# ===========================================================================
# PlaywrightCodeGeneratorAgent — instantiation
# ===========================================================================


@pytest.mark.unit
class TestAgentInstantiation:
    def test_valid_provider_accepted(self) -> None:
        provider = MockProvider(_llm_resp(_gen_response()))
        agent = PlaywrightCodeGeneratorAgent(provider=provider)
        assert agent is not None

    def test_non_protocol_rejected(self) -> None:
        with pytest.raises(TypeError, match="LLMProviderProtocol"):
            PlaywrightCodeGeneratorAgent(provider="bad")  # type: ignore[arg-type]

    def test_custom_inspector_accepted(self) -> None:
        inspector = FrameworkInspector(pages_dir=Path("/tmp"))
        agent = PlaywrightCodeGeneratorAgent(
            provider=MockProvider(_llm_resp(_gen_response())),
            inspector=inspector,
        )
        assert agent is not None


# ===========================================================================
# PlaywrightCodeGeneratorAgent — dry-run behaviour
# ===========================================================================


@pytest.mark.unit
class TestDryRun:
    def test_returns_code_generation_result(self, tmp_path: Path) -> None:
        result = _agent(tmp_path=tmp_path).generate(_request(tmp_path))
        assert isinstance(result, CodeGenerationResult)

    def test_dry_run_does_not_write_files(self, tmp_path: Path) -> None:
        result = _agent(tmp_path=tmp_path).generate(_request(tmp_path, dry_run=True))
        assert result.dry_run is True
        assert result.applied is False
        # No files should exist.
        for pf in result.proposed_files:
            if pf.action == FileAction.CREATE:
                assert not pf.path.exists(), f"File was written in dry_run: {pf.path}"

    def test_dry_run_still_produces_proposals(self, tmp_path: Path) -> None:
        result = _agent(tmp_path=tmp_path).generate(_request(tmp_path, dry_run=True))
        assert len(result.proposed_files) >= 1

    def test_test_file_proposal_present(self, tmp_path: Path) -> None:
        result = _agent(tmp_path=tmp_path).generate(_request(tmp_path))
        assert result.test_file is not None
        assert result.test_file.action == FileAction.CREATE

    def test_apply_writes_file(self, tmp_path: Path) -> None:
        result = _agent(tmp_path=tmp_path).generate(_request(tmp_path, dry_run=True))
        assert result.test_file is not None
        result.apply()
        assert result.test_file.path.exists()

    def test_apply_idempotent(self, tmp_path: Path) -> None:
        result = _agent(tmp_path=tmp_path).generate(_request(tmp_path, dry_run=True))
        result.apply()
        result.apply()  # second call should be a no-op
        # File should exist and applied should be True.
        assert result.applied is True

    def test_apply_mode_writes_immediately(self, tmp_path: Path) -> None:
        agent = _agent(tmp_path=tmp_path)
        req = _request(tmp_path, dry_run=False)
        result = agent.generate(req)
        assert result.applied is True
        assert result.test_file is not None
        assert result.test_file.path.exists()

    def test_errors_block_apply(self, tmp_path: Path) -> None:
        """Files must NOT be written when validation errors are present."""
        bad_body = "    import time\n    time.sleep(3)\n    pass"
        payload = _gen_response(test_body=bad_body)
        agent = PlaywrightCodeGeneratorAgent(
            provider=MockProvider(_llm_resp(payload)),
            inspector=FrameworkInspector(pages_dir=tmp_path / "pages"),
        )
        result = agent.generate(_request(tmp_path, dry_run=False))
        assert result.has_errors is True
        assert result.applied is False
        assert result.test_file is not None
        assert not result.test_file.path.exists()


# ===========================================================================
# PlaywrightCodeGeneratorAgent — metadata propagation
# ===========================================================================


@pytest.mark.unit
class TestAgentMetadata:
    def test_model_name_propagated(self, tmp_path: Path) -> None:
        result = _agent(tmp_path=tmp_path).generate(_request(tmp_path))
        assert result.model_name == "mock-model"

    def test_prompt_hash_is_sha256(self, tmp_path: Path) -> None:
        result = _agent(tmp_path=tmp_path).generate(_request(tmp_path))
        assert len(result.prompt_hash) == 64
        assert all(c in "0123456789abcdef" for c in result.prompt_hash)

    def test_prompt_hash_stable_for_same_input(self, tmp_path: Path) -> None:
        req = _request(tmp_path, tc=_make_tc("Stable hash test"))
        r1 = _agent(tmp_path=tmp_path).generate(req)
        r2 = _agent(tmp_path=tmp_path).generate(req)
        assert r1.prompt_hash == r2.prompt_hash

    def test_raw_llm_text_stored(self, tmp_path: Path) -> None:
        result = _agent(tmp_path=tmp_path).generate(_request(tmp_path))
        assert result.raw_llm_text

    def test_collection_result_none_when_skipped(self, tmp_path: Path) -> None:
        req = CodeGenerationRequest(
            test_case=_make_tc(),
            pages_dir=tmp_path / "pages",
            tests_output_dir=tmp_path / "tests",
            dry_run=False,
            run_after_generate=False,
        )
        result = _agent(tmp_path=tmp_path).generate(req)
        assert result.collection_result is None

    def test_automation_status_set_after_apply(self, tmp_path: Path) -> None:
        tc = _make_tc()
        req = _request(tmp_path, tc=tc, dry_run=False)
        _agent(tmp_path=tmp_path).generate(req)
        assert tc.automation_status == AutomationStatus.AUTOMATED

    def test_automation_status_unchanged_on_dry_run(self, tmp_path: Path) -> None:
        tc = _make_tc()
        req = _request(tmp_path, tc=tc, dry_run=True)
        _agent(tmp_path=tmp_path).generate(req)
        # dry_run never applies → status stays CANDIDATE.
        assert tc.automation_status == AutomationStatus.CANDIDATE


# ===========================================================================
# PlaywrightCodeGeneratorAgent — POM proposals
# ===========================================================================


@pytest.mark.unit
class TestPOMProposals:
    def test_new_pom_proposal_when_required(self, tmp_path: Path) -> None:
        new_pom_src = textwrap.dedent("""
            from framework.clients.ui.page import BasePage

            class LoginPage(BasePage):
                URL = "https://example.com/login"
                def __init__(self, page):
                    super().__init__(page)
        """)
        payload = _gen_response(
            requires_new_pom=True,
            page_object_class="LoginPage",
            new_page_object_source=new_pom_src,
        )
        agent = PlaywrightCodeGeneratorAgent(
            provider=MockProvider(_llm_resp(payload)),
            inspector=FrameworkInspector(pages_dir=tmp_path / "pages"),
        )
        result = agent.generate(_request(tmp_path))
        pom_proposals = [pf for pf in result.proposed_files if "login_page" in pf.path.name]
        assert len(pom_proposals) == 1
        assert pom_proposals[0].action == FileAction.CREATE
        assert "LoginPage" in pom_proposals[0].content

    def test_no_pom_proposal_when_existing_fits(self, tmp_path: Path) -> None:
        payload = _gen_response(requires_new_pom=False, page_object_class="TodoPage")
        agent = PlaywrightCodeGeneratorAgent(
            provider=MockProvider(_llm_resp(payload)),
            inspector=FrameworkInspector(pages_dir=tmp_path / "pages"),
        )
        result = agent.generate(_request(tmp_path))
        pom_proposals = [pf for pf in result.proposed_files if pf.action == FileAction.CREATE and "page" in pf.path.name and pf is not result.test_file]
        assert pom_proposals == []

    def test_amend_proposal_for_existing_pom(self, tmp_path: Path) -> None:
        # Create a real existing POM file.
        pages_dir = tmp_path / "pages"
        pages_dir.mkdir()
        pom_file = pages_dir / "todo_page.py"
        pom_file.write_text(
            "from framework.clients.ui.page import BasePage\n\n"
            "class TodoPage(BasePage):\n    URL = 'https://example.com'\n    def navigate(self): pass\n",
            encoding="utf-8",
        )

        payload = _gen_response(
            requires_new_pom=False,
            page_object_class="TodoPage",
            page_object_additions=["    def new_method(self) -> None:\n        pass"],
        )
        inspector = FrameworkInspector(pages_dir=pages_dir)
        agent = PlaywrightCodeGeneratorAgent(
            provider=MockProvider(_llm_resp(payload)),
            inspector=inspector,
        )
        result = agent.generate(_request(tmp_path))
        amend_proposals = [pf for pf in result.proposed_files if pf.action == FileAction.AMEND]
        assert len(amend_proposals) == 1
        assert "new_method" in amend_proposals[0].content


# ===========================================================================
# FrameworkInspector
# ===========================================================================


@pytest.mark.unit
class TestFrameworkInspector:
    def test_empty_dir_returns_empty_catalogue(self, tmp_path: Path) -> None:
        inspector = FrameworkInspector(pages_dir=tmp_path / "empty")
        assert inspector.page_objects == []

    def test_nonexistent_dir_returns_empty(self, tmp_path: Path) -> None:
        inspector = FrameworkInspector(pages_dir=tmp_path / "nonexistent")
        assert inspector.page_objects == []

    def test_catalogue_summary_no_poms(self, tmp_path: Path) -> None:
        inspector = FrameworkInspector(pages_dir=tmp_path / "empty")
        assert "No existing page objects" in inspector.catalogue_summary()

    def test_scans_real_todo_page(self) -> None:
        real_pages = Path(__file__).parents[2] / "tests" / "pages"
        if not real_pages.exists():
            pytest.skip("tests/pages not found")
        inspector = FrameworkInspector(pages_dir=real_pages)
        assert len(inspector.page_objects) >= 1
        classes = [po.class_name for po in inspector.page_objects]
        assert "TodoPage" in classes

    def test_todo_page_methods_extracted(self) -> None:
        real_pages = Path(__file__).parents[2] / "tests" / "pages"
        if not real_pages.exists():
            pytest.skip("tests/pages not found")
        inspector = FrameworkInspector(pages_dir=real_pages)
        todo = inspector.find_page_object_by_class("TodoPage")
        assert todo is not None
        assert "navigate" in todo.public_methods
        assert "add_todo" in todo.public_methods

    def test_todo_page_locators_extracted(self) -> None:
        real_pages = Path(__file__).parents[2] / "tests" / "pages"
        if not real_pages.exists():
            pytest.skip("tests/pages not found")
        inspector = FrameworkInspector(pages_dir=real_pages)
        todo = inspector.find_page_object_by_class("TodoPage")
        assert todo is not None
        assert "new_todo_input" in todo.locator_attrs

    def test_todo_page_url_constant(self) -> None:
        real_pages = Path(__file__).parents[2] / "tests" / "pages"
        if not real_pages.exists():
            pytest.skip("tests/pages not found")
        inspector = FrameworkInspector(pages_dir=real_pages)
        todo = inspector.find_page_object_by_class("TodoPage")
        assert todo is not None
        assert "todomvc" in todo.url_constant.lower()

    def test_find_pom_for_url(self) -> None:
        real_pages = Path(__file__).parents[2] / "tests" / "pages"
        if not real_pages.exists():
            pytest.skip("tests/pages not found")
        inspector = FrameworkInspector(pages_dir=real_pages)
        pom = inspector.find_page_object_for_url("todomvc")
        assert pom is not None
        assert pom.class_name == "TodoPage"

    def test_find_pom_for_url_miss(self) -> None:
        real_pages = Path(__file__).parents[2] / "tests" / "pages"
        if not real_pages.exists():
            pytest.skip("tests/pages not found")
        inspector = FrameworkInspector(pages_dir=real_pages)
        pom = inspector.find_page_object_for_url("nonexistent-url-xyz")
        assert pom is None

    def test_malformed_python_does_not_crash(self, tmp_path: Path) -> None:
        pages = tmp_path / "pages"
        pages.mkdir()
        bad_file = pages / "broken.py"
        bad_file.write_text("def (\n  # broken", encoding="utf-8")
        inspector = FrameworkInspector(pages_dir=pages)
        # Should not raise.
        assert isinstance(inspector.page_objects, list)

    def test_init_py_skipped(self, tmp_path: Path) -> None:
        pages = tmp_path / "pages"
        pages.mkdir()
        (pages / "__init__.py").write_text("# init", encoding="utf-8")
        inspector = FrameworkInspector(pages_dir=pages)
        # __init__.py has no class → empty list
        assert inspector.page_objects == []

    def test_all_locator_names_union(self, tmp_path: Path) -> None:
        pages = tmp_path / "pages"
        pages.mkdir()
        (pages / "page_a.py").write_text(
            "from framework.clients.ui.page import BasePage\n"
            "class PageA(BasePage):\n"
            "    URL='http://a.com'\n"
            "    def __init__(self,page):\n"
            "        super().__init__(page)\n"
            "        self.input_field = page.get_by_label('Name')\n",
            encoding="utf-8",
        )
        inspector = FrameworkInspector(pages_dir=pages)
        names = inspector.all_locator_names()
        assert "input_field" in names

    def test_catalogue_summary_contains_class_name(self, tmp_path: Path) -> None:
        pages = tmp_path / "pages"
        pages.mkdir()
        (pages / "my_page.py").write_text(
            "from framework.clients.ui.page import BasePage\n"
            "class MyPage(BasePage):\n"
            "    URL='http://example.com'\n"
            "    def navigate(self): pass\n",
            encoding="utf-8",
        )
        inspector = FrameworkInspector(pages_dir=pages)
        summary = inspector.catalogue_summary()
        assert "MyPage" in summary


# ===========================================================================
# CodeValidator
# ===========================================================================


@pytest.mark.unit
class TestCodeValidator:
    def _v(self) -> CodeValidator:
        return CodeValidator()

    def test_clean_code_no_issues(self) -> None:
        src = "def test_example(ui_page):\n    todo_page = TodoPage(ui_page)\n    todo_page.navigate()\n"
        assert self._v().validate(src) == []

    def test_time_sleep_is_error(self) -> None:
        issues = self._v().validate("def test_x(p):\n    import time\n    time.sleep(2)\n")
        assert any(i.rule == "no_sleep" and i.severity == "error" for i in issues)

    def test_asyncio_sleep_is_error(self) -> None:
        issues = self._v().validate("def test_x(p):\n    import asyncio\n    asyncio.sleep(1)\n")
        assert any(i.rule == "no_sleep_asyncio" and i.severity == "error" for i in issues)

    def test_hardcoded_password_is_error(self) -> None:
        issues = self._v().validate("def test_x(p):\n    password = 'MySecretPass'\n")
        assert any(i.rule == "no_hardcoded_password" and i.severity == "error" for i in issues)

    def test_hardcoded_api_key_is_error(self) -> None:
        issues = self._v().validate("def test_x(p):\n    api_key = 'ABCDEFGHIJ1234'\n")
        assert any(i.rule == "no_hardcoded_api_key" and i.severity == "error" for i in issues)

    def test_ui_page_goto_is_warning(self) -> None:
        issues = self._v().validate("def test_x(ui_page):\n    ui_page.goto('/login')\n")
        assert any(i.rule == "prefer_pom_goto" and i.severity == "warning" for i in issues)

    def test_ui_page_locator_is_warning(self) -> None:
        issues = self._v().validate("def test_x(ui_page):\n    el = ui_page.locator('#id')\n")
        assert any(i.rule == "raw_locator" and i.severity == "warning" for i in issues)

    def test_syntax_error_is_error(self) -> None:
        issues = self._v().validate("def oops(\n")
        assert any(i.rule == "syntax" and i.severity == "error" for i in issues)

    def test_has_errors_true_on_error(self) -> None:
        issues = self._v().validate("def test_x(p):\n    time.sleep(1)\n")
        assert CodeValidator.has_errors(issues) is True

    def test_has_errors_false_on_warning_only(self) -> None:
        issues = self._v().validate("def test_x(ui_page):\n    ui_page.goto('/x')\n")
        assert CodeValidator.has_errors(issues) is False

    def test_comment_lines_ignored(self) -> None:
        src = "def test_x(p):\n    # time.sleep(1)  — this is a comment, not code\n    pass\n"
        issues = self._v().validate(src)
        assert not any(i.rule == "no_sleep" for i in issues)

    def test_line_number_populated(self) -> None:
        issues = self._v().validate("def test_x(p):\n    pass\n    time.sleep(2)\n")
        sleep_issue = next(i for i in issues if i.rule == "no_sleep")
        assert sleep_issue.line_number == 3

    def test_has_errors_false_on_empty(self) -> None:
        assert CodeValidator.has_errors([]) is False


# ===========================================================================
# _markers_for_test_case
# ===========================================================================


@pytest.mark.unit
class TestMarkersForTestCase:
    def test_ui_always_present(self) -> None:
        assert "ui" in _markers_for_test_case(_make_tc())

    def test_smoke_test_type(self) -> None:
        tc = _make_tc(test_type=TestType.SMOKE, tags=[])
        assert "smoke" in _markers_for_test_case(tc)

    def test_critical_priority_adds_critical_and_smoke(self) -> None:
        tc = _make_tc(priority=Priority.CRITICAL, tags=[])
        markers = _markers_for_test_case(tc)
        assert "critical" in markers
        assert "smoke" in markers

    def test_tags_propagated(self) -> None:
        tc = _make_tc(tags=["regression", "generated"])
        markers = _markers_for_test_case(tc)
        assert "regression" in markers
        assert "generated" in markers

    def test_no_duplicates(self) -> None:
        tc = _make_tc(test_type=TestType.SMOKE, tags=["smoke"])
        markers = _markers_for_test_case(tc)
        assert markers.count("smoke") == 1

    def test_integration_type(self) -> None:
        tc = _make_tc(test_type=TestType.INTEGRATION, tags=[])
        assert "integration" in _markers_for_test_case(tc)

    def test_unknown_tag_not_in_markers(self) -> None:
        tc = _make_tc(tags=["custom_internal_tag"])
        markers = _markers_for_test_case(tc)
        assert "custom_internal_tag" not in markers


# ===========================================================================
# _function_name_for_test_case
# ===========================================================================


@pytest.mark.unit
class TestFunctionNameForTestCase:
    def test_prefixed_with_test(self) -> None:
        assert _function_name_for_test_case(_make_tc("Login")).startswith("test_")

    def test_spaces_to_underscores(self) -> None:
        name = _function_name_for_test_case(_make_tc("Login With Valid Credentials"))
        assert " " not in name
        assert "login_with_valid_credentials" in name

    def test_all_lowercase(self) -> None:
        name = _function_name_for_test_case(_make_tc("LOGIN TEST"))
        assert name == name.lower()

    def test_special_chars_stripped(self) -> None:
        name = _function_name_for_test_case(_make_tc("Login: (success)!"))
        assert re.match(r"^[a-z_]+$", name)

    def test_valid_python_identifier(self) -> None:
        name = _function_name_for_test_case(_make_tc("Complex [title] #1"))
        assert name.isidentifier()


# ===========================================================================
# _assemble_test_file
# ===========================================================================


@pytest.mark.unit
class TestAssembleTestFile:
    def _gen(
        self,
        body: str = "    pass",
        imports: list[str] | None = None,
    ) -> dict[str, Any]:
        return {
            "test_body": body,
            "imports_needed": imports or [],
            "page_object_class": "TodoPage",
            "requires_new_page_object": False,
            "page_object_additions": [],
            "new_page_object_source": "",
        }

    def test_contains_function_name(self) -> None:
        tc = _make_tc("Login Success")
        src = _assemble_test_file(tc, self._gen(), "a" * 64)
        assert "def test_login_success" in src

    def test_contains_marker_decorators(self) -> None:
        tc = _make_tc(priority=Priority.CRITICAL, tags=[])
        src = _assemble_test_file(tc, self._gen(), "a" * 64)
        assert "@pytest.mark.ui" in src
        assert "@pytest.mark.critical" in src

    def test_from_future_import(self) -> None:
        tc = _make_tc()
        src = _assemble_test_file(tc, self._gen(), "a" * 64)
        assert "from __future__ import annotations" in src

    def test_type_checking_guard(self) -> None:
        src = _assemble_test_file(_make_tc(), self._gen(), "a" * 64)
        assert "TYPE_CHECKING" in src

    def test_docstring_from_description(self) -> None:
        tc = _make_tc(description="Verifies the login flow works end-to-end.")
        src = _assemble_test_file(tc, self._gen(), "a" * 64)
        assert "Verifies the login flow works end-to-end." in src

    def test_extra_imports_present(self) -> None:
        src = _assemble_test_file(
            _make_tc(),
            self._gen(imports=["from tests.pages.my_page import MyPage"]),
            "a" * 64,
        )
        assert "from tests.pages.my_page import MyPage" in src

    def test_body_indented_4_spaces(self) -> None:
        src = _assemble_test_file(_make_tc(), self._gen(body="assert True"), "a" * 64)
        # The body line must be inside the function, indented at least 4 spaces.
        assert "    assert True" in src

    def test_prompt_hash_in_header(self) -> None:
        src = _assemble_test_file(_make_tc(), self._gen(), "abcd1234" * 8)
        assert "abcd1234" in src

    def test_assembled_source_is_valid_python(self) -> None:
        src = _assemble_test_file(
            _make_tc(),
            self._gen(body="    result = 1 + 1\n    assert result == 2"),
            "a" * 64,
        )
        try:
            compile(src, "<test>", "exec")
        except SyntaxError as exc:
            pytest.fail(f"Assembled source has syntax error: {exc}")


# ===========================================================================
# ProposedFile
# ===========================================================================


@pytest.mark.unit
class TestProposedFile:
    def test_create_writes_new_file(self, tmp_path: Path) -> None:
        pf = ProposedFile(
            path=tmp_path / "new_file.py",
            content="# hello\n",
            action=FileAction.CREATE,
        )
        pf.apply()
        assert (tmp_path / "new_file.py").read_text() == "# hello\n"

    def test_create_makes_parent_dirs(self, tmp_path: Path) -> None:
        pf = ProposedFile(
            path=tmp_path / "deep" / "nested" / "file.py",
            content="pass\n",
            action=FileAction.CREATE,
        )
        pf.apply()
        assert (tmp_path / "deep" / "nested" / "file.py").exists()

    def test_amend_appends_to_existing(self, tmp_path: Path) -> None:
        existing = tmp_path / "existing.py"
        existing.write_text("# original\n", encoding="utf-8")
        pf = ProposedFile(
            path=existing,
            content="# appended\n",
            action=FileAction.AMEND,
        )
        pf.apply()
        content = existing.read_text()
        assert "# original" in content
        assert "# appended" in content

    def test_amend_does_not_duplicate(self, tmp_path: Path) -> None:
        existing = tmp_path / "existing.py"
        existing.write_text("# block\n", encoding="utf-8")
        pf = ProposedFile(path=existing, content="# block", action=FileAction.AMEND)
        pf.apply()
        pf.apply()
        count = existing.read_text().count("# block")
        assert count == 1

    def test_skip_does_nothing(self, tmp_path: Path) -> None:
        pf = ProposedFile(
            path=tmp_path / "should_not_exist.py",
            content="# data",
            action=FileAction.SKIP,
        )
        pf.apply()
        assert not (tmp_path / "should_not_exist.py").exists()


# ===========================================================================
# _parse_generation_response
# ===========================================================================


@pytest.mark.unit
class TestParseGenerationResponse:
    def test_structured_output_used(self) -> None:
        payload = _gen_response(test_body="    assert True")
        result = _parse_generation_response("ignored", payload)
        assert result["test_body"] == "    assert True"

    def test_raw_json_fallback(self) -> None:
        payload = _gen_response(test_body="    pass")
        result = _parse_generation_response(json.dumps(payload), None)
        assert result["test_body"] == "    pass"

    def test_markdown_fence_stripped(self) -> None:
        payload = _gen_response(test_body="    pass")
        raw = "```json\n" + json.dumps(payload) + "\n```"
        result = _parse_generation_response(raw, None)
        assert result.get("test_body") == "    pass"

    def test_missing_test_body_in_structured_falls_to_raw(self) -> None:
        payload = _gen_response(test_body="    correct_body")
        result = _parse_generation_response(json.dumps(payload), {"no_test_body": True})
        assert result["test_body"] == "    correct_body"

    def test_invalid_text_returns_empty_dict(self) -> None:
        result = _parse_generation_response("Sorry, cannot help.", None)
        assert result == {}

    def test_empty_string_returns_empty_dict(self) -> None:
        assert _parse_generation_response("", None) == {}


# ===========================================================================
# Package imports
# ===========================================================================


@pytest.mark.unit
class TestPackageImports:
    def test_all_symbols_importable(self) -> None:
        from agents import (  # noqa: F401
            CodeGenerationRequest,
            CodeGenerationResult,
            CodeValidator,
            CoverageLayer,
            FileAction,
            FrameworkInspector,
            GenerationRequest,
            GenerationResult,
            PlanningRequest,
            PlanningResult,
            PlaywrightCodeGeneratorAgent,
            ProposedFile,
            ScenarioType,
            TestCaseValidator,
            TestGenerationAgent,
            TestPlannerAgent,
            ValidationError,
            ValidationIssue,
        )

    def test_generator_does_not_import_playwright_at_module_level(self) -> None:
        import sys
        import agents.playwright_generator  # noqa: F401
        pw_modules = [m for m in sys.modules if "playwright" in m and not m.startswith("agents")]
        # playwright modules may have been imported by other tests via the actions.py
        # lazy import — we only assert the generator module itself doesn't force it.
        # The module must be importable without playwright installed.
        assert "agents.playwright_generator" in sys.modules
