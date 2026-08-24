"""Smoke tests verifying repository skeleton structure, package importability, and markers."""

import pytest


@pytest.mark.smoke
def test_framework_package_import(framework_version: str) -> None:
    """Verify that the framework package imports cleanly and reports version."""
    assert framework_version == "0.1.0"


@pytest.mark.smoke
@pytest.mark.critical
def test_modular_package_structure() -> None:
    """Verify that all decoupled top-level packages are importable."""
    import agents
    import framework
    import framework.clients
    import framework.core
    import integrations
    import llm
    import models
    import orchestration

    assert framework is not None
    assert agents is not None
    assert llm is not None
    assert models is not None
    assert integrations is not None
    assert orchestration is not None
