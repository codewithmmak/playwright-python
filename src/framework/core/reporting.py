"""Centralized reporting configuration for the QA framework.

Three responsibilities live here:

``ArtifactPaths``
    Single source of truth for every output path used by the test suite.
    All pytest flags, conftest fixtures, and CLI commands derive their
    paths from this class so they never diverge.

``LogManager``
    Attaches a rotating file handler to the root framework logger so that
    every ``get_logger()`` call in the framework writes to a persistent
    log file under ``artifacts/logs/``.  Called once from the pytest
    ``pytest_configure`` hook.

``ReportConfig``
    Translates a named run-mode (local / smoke / regression / unit) into
    the exact list of pytest CLI arguments required to produce the full
    set of artifacts for that mode.  ``scripts/dev.py`` and CI pipelines
    both source their flags from here, guaranteeing consistency.
"""

from __future__ import annotations

import logging
import logging.handlers
from dataclasses import dataclass, field
from pathlib import Path


# ---------------------------------------------------------------------------
# Root repository path — resolved once, used by all path helpers.
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parents[3]  # src/framework/core/ → repo root


# ===========================================================================
# ArtifactPaths
# ===========================================================================


@dataclass(frozen=True)
class ArtifactPaths:
    """Canonical paths for every artifact produced during a test run.

    All directories are relative to the repository root.  Create them
    with ``ensure_dirs()`` before the test session starts.

    Args:
        run_id: Optional identifier appended to log filenames so parallel
                CI matrix jobs do not overwrite each other's logs.
    """

    run_id: str = ""

    # ---- Report outputs ------------------------------------------------
    reports_dir: Path = _REPO_ROOT / "artifacts" / "reports"

    @property
    def junit_xml(self) -> Path:
        """JUnit XML consumed by GitHub Actions / GitLab CI test reports."""
        return self.reports_dir / "junit.xml"

    @property
    def html_report(self) -> Path:
        """Self-contained pytest-html report (no external asset dependencies)."""
        return self.reports_dir / "report.html"

    @property
    def coverage_xml(self) -> Path:
        """Cobertura-format coverage XML for CI coverage widgets."""
        return self.reports_dir / "coverage.xml"

    @property
    def coverage_html_dir(self) -> Path:
        """HTML coverage report directory."""
        return self.reports_dir / "coverage_html"

    # ---- Playwright artifacts ------------------------------------------
    @property
    def screenshots_dir(self) -> Path:
        """Full-page PNG screenshots captured on UI test failure."""
        return _REPO_ROOT / "artifacts" / "screenshots"

    @property
    def traces_dir(self) -> Path:
        """Playwright trace ZIP archives (opened with ``playwright show-trace``)."""
        return _REPO_ROOT / "artifacts" / "traces"

    @property
    def videos_dir(self) -> Path:
        """WebM videos recorded when ``--record-video`` is passed."""
        return _REPO_ROOT / "artifacts" / "videos"

    # ---- Logs -----------------------------------------------------------
    @property
    def logs_dir(self) -> Path:
        """Directory for persistent rotating log files."""
        return _REPO_ROOT / "artifacts" / "logs"

    @property
    def log_file(self) -> Path:
        """Path to the current-run log file."""
        suffix = f"-{self.run_id}" if self.run_id else ""
        return self.logs_dir / f"test-run{suffix}.log"

    # ---- Helpers -------------------------------------------------------
    def ensure_dirs(self) -> None:
        """Create all artifact directories if they do not already exist."""
        for directory in (
            self.reports_dir,
            self.screenshots_dir,
            self.traces_dir,
            self.videos_dir,
            self.logs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def as_pytest_flags(self) -> list[str]:
        """Return the pytest artifact flags that point to these paths.

        These flags are added to every invocation regardless of run mode.
        Run-mode-specific flags (markers, parallelism, coverage) are
        added separately by ``ReportConfig``.
        """
        return [
            f"--junitxml={self.junit_xml}",
            f"--html={self.html_report}",
            "--self-contained-html",
        ]


# ===========================================================================
# LogManager
# ===========================================================================


class LogManager:
    """Attaches a rotating file handler to the framework logger hierarchy.

    Call ``LogManager.attach(paths)`` once from ``pytest_configure`` so
    that every ``get_logger()`` call in the framework appends to the same
    log file for the entire test session.

    The handler is a ``RotatingFileHandler`` capped at 10 MB with two
    backup files — enough to keep the last three runs locally without
    growing unbounded on long-lived developer machines.
    """

    _FORMATTER = logging.Formatter(
        fmt="%(asctime)s [%(levelname)-8s] [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    _MAX_BYTES = 10 * 1024 * 1024  # 10 MB
    _BACKUP_COUNT = 2

    @classmethod
    def attach(cls, paths: ArtifactPaths, level: int = logging.DEBUG) -> logging.Handler:
        """Attach a rotating file handler to capture all framework and test logs.

        The handler is attached to the **root** Python logger with a filter
        that restricts output to loggers whose name starts with ``framework``
        or ``tests``.  This is necessary because ``get_logger()`` creates
        child loggers with ``propagate = False`` (to avoid duplicate console
        output); attaching to a parent logger would be silently bypassed.
        Attaching to the root logger ensures the file handler receives
        every record regardless of ``propagate`` settings on child loggers.

        Args:
            paths: ``ArtifactPaths`` instance providing the log file path.
            level:  Minimum log level written to the file (default: DEBUG).

        Returns:
            The handler that was attached, so callers can detach it later.
        """
        paths.logs_dir.mkdir(parents=True, exist_ok=True)

        handler = logging.handlers.RotatingFileHandler(
            filename=str(paths.log_file),
            maxBytes=cls._MAX_BYTES,
            backupCount=cls._BACKUP_COUNT,
            encoding="utf-8",
        )
        handler.setLevel(level)
        handler.setFormatter(cls._FORMATTER)

        # Filter: only write records from framework.* and tests.* loggers.
        class _FrameworkFilter(logging.Filter):
            def filter(self, record: logging.LogRecord) -> bool:
                return record.name.startswith(("framework", "tests"))

        handler.addFilter(_FrameworkFilter())

        # Attach to root so records reach the handler even when child loggers
        # have propagate=False — each logger still calls its own handlers first,
        # then propagates to root if propagate=True; but root-level handlers
        # receive ALL records that reach root.  Since child loggers with
        # propagate=False do NOT propagate, we must add the handler directly
        # to every already-created framework/tests logger AND to root for
        # any loggers created after this point.
        logging.root.addHandler(handler)

        # Also add to any already-instantiated loggers with propagate=False
        # so records from this session's early setup phase are captured.
        for name, existing_logger in list(logging.Logger.manager.loggerDict.items()):
            if isinstance(existing_logger, logging.Logger):
                if name.startswith(("framework", "tests")) and not existing_logger.propagate:
                    existing_logger.addHandler(handler)

        return handler

    @classmethod
    def detach(cls, handler: logging.Handler) -> None:
        """Remove *handler* from the root logger and all child loggers."""
        logging.root.removeHandler(handler)
        for name, existing_logger in list(logging.Logger.manager.loggerDict.items()):
            if isinstance(existing_logger, logging.Logger):
                if name.startswith(("framework", "tests")):
                    existing_logger.removeHandler(handler)
        handler.close()


# ===========================================================================
# ReportConfig
# ===========================================================================

# Run-mode definitions.  Each entry maps a mode name to the pytest flags
# that control test selection, parallelism, and coverage for that mode.
# Artifact path flags are injected separately via ArtifactPaths.as_pytest_flags().

_MODE_FLAGS: dict[str, list[str]] = {
    # ---- unit ---------------------------------------------------------------
    # Fast, no I/O, no browser.  Full coverage report.
    "unit": [
        "-m", "unit",
        "-v",
        "--cov=src",
        "--cov-report=term-missing",
        "--cov-report=xml",          # coverage.xml consumed by CI
        "--tb=short",
    ],
    # ---- smoke --------------------------------------------------------------
    # Critical-path sanity check.  Parallel execution, no coverage overhead.
    "smoke": [
        "-m", "smoke",
        "-v",
        "-n", "auto",
        "--tb=short",
    ],
    # ---- regression ---------------------------------------------------------
    # Full suite excluding slow tests.  Parallel, with coverage.
    "regression": [
        "-m", "not slow",
        "-v",
        "-n", "auto",
        "--cov=src",
        "--cov-report=term-missing",
        "--cov-report=xml",
        "--tb=short",
    ],
    # ---- local --------------------------------------------------------------
    # Developer full run: all tests, single-process, verbose.
    "local": [
        "-v",
        "--tb=long",
        "--cov=src",
        "--cov-report=term-missing",
        "--cov-report=xml",
        "--cov-report=html",
    ],
    # ---- ci -----------------------------------------------------------------
    # CI default: all tests, parallel, concise output.
    "ci": [
        "-v",
        "-n", "auto",
        "--tb=short",
        "--cov=src",
        "--cov-report=xml",
    ],
}


@dataclass
class ReportConfig:
    """Resolved pytest CLI argument list for a named run mode.

    Args:
        mode:  One of ``unit``, ``smoke``, ``regression``, ``local``, ``ci``.
        paths: ``ArtifactPaths`` instance for this run.
        extra: Additional pytest flags appended after the mode flags
               (e.g. ``["--headed"]`` for a local UI debug run).

    Example::

        config = ReportConfig("smoke", ArtifactPaths())
        subprocess.run(["python", "-m", "pytest"] + config.argv)
    """

    mode: str
    paths: ArtifactPaths = field(default_factory=ArtifactPaths)
    extra: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        valid = set(_MODE_FLAGS)
        if self.mode not in valid:
            raise ValueError(f"Unknown run mode '{self.mode}'. Valid modes: {sorted(valid)}")

    @property
    def argv(self) -> list[str]:
        """Full pytest argument list: mode flags + artifact flags + extra flags."""
        # Coverage XML path needs to be aligned with ArtifactPaths.
        base = list(_MODE_FLAGS[self.mode])

        # Inject coverage report destinations that reference ArtifactPaths.
        if "--cov-report=xml" in base:
            idx = base.index("--cov-report=xml")
            base[idx] = f"--cov-report=xml:{self.paths.coverage_xml}"
        if "--cov-report=html" in base:
            idx = base.index("--cov-report=html")
            base[idx] = f"--cov-report=html:{self.paths.coverage_html_dir}"

        return base + self.paths.as_pytest_flags() + self.extra

    def __str__(self) -> str:
        return f"ReportConfig(mode={self.mode!r}, argv={self.argv})"
