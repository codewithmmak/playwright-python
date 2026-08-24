"""Unit tests for repository CLI tooling scripts (dev.py and validate_ci.py)."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml

from scripts import dev, validate_ci


class TestDevScript:
    """Tests for scripts/dev.py CLI runner and utilities."""

    def test_sanitize_cmd_masks_password(self) -> None:
        cmd = ["python", "run.py", "--password=super_secret_123", "--user=qa"]
        sanitized = dev._sanitize_cmd(cmd)
        assert "super_secret_123" not in sanitized
        assert "--password=[REDACTED]" in sanitized
        assert "--user=qa" in sanitized

    def test_sanitize_cmd_masks_token_and_bearer(self) -> None:
        cmd = ["pytest", "--token=ghp_ABC123456789", "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"]
        sanitized = dev._sanitize_cmd(cmd)
        assert "ghp_ABC123456789" not in sanitized
        assert "--token=[REDACTED]" in sanitized
        assert "Bearer [REDACTED]" in sanitized

    def test_python_executable_resolution(self) -> None:
        py_path = dev._python()
        assert isinstance(py_path, str)
        assert len(py_path) > 0
        assert Path(py_path).exists() or py_path == sys.executable

    @patch("subprocess.run")
    def test_run_success(self, mock_run: MagicMock) -> None:
        mock_run.return_value = MagicMock(returncode=0)
        exit_code = dev._run(["python", "--version"], description="Check Python version")
        assert exit_code == 0
        mock_run.assert_called_once()

    @patch("subprocess.run")
    def test_run_failure(self, mock_run: MagicMock) -> None:
        mock_run.return_value = MagicMock(returncode=1)
        exit_code = dev._run(["false"], description="Intentional failure")
        assert exit_code == 1


class TestValidateCIScript:
    """Tests for scripts/validate_ci.py CI validation engine."""

    def test_load_yaml_valid(self, tmp_path: Path) -> None:
        sample_yml = tmp_path / "valid.yml"
        sample_yml.write_text("name: Test\non:\n  push:\n    branches: [main]\n", encoding="utf-8")
        data = validate_ci._load_yaml(sample_yml)
        assert data is not None
        assert data.get("name") == "Test"

    def test_load_yaml_invalid(self, tmp_path: Path) -> None:
        broken_yml = tmp_path / "broken.yml"
        broken_yml.write_text("name: [unclosed list", encoding="utf-8")
        data = validate_ci._load_yaml(broken_yml)
        assert data is None

    def test_check_composite_action(self, tmp_path: Path) -> None:
        action_data = {
            "name": "Setup QA",
            "runs": {
                "using": "composite",
                "steps": [{"name": "Step 1", "run": "echo 1"}],
            },
        }
        action_path = tmp_path / "action.yml"
        initial_failures = len(validate_ci._failures)
        validate_ci._check_composite_action(action_path, action_data)
        assert len(validate_ci._failures) == initial_failures

    def test_check_composite_action_invalid_runs_using(self, tmp_path: Path) -> None:
        action_data = {
            "name": "Setup QA",
            "runs": {
                "using": "docker",
                "steps": [],
            },
        }
        action_path = tmp_path / "action.yml"
        initial_failures = len(validate_ci._failures)
        validate_ci._check_composite_action(action_path, action_data)
        assert len(validate_ci._failures) > initial_failures

    def test_validate_ci_main_execution(self) -> None:
        validate_ci._failures.clear()
        exit_code = validate_ci.main()
        assert exit_code == 0
        assert len(validate_ci._failures) == 0
