"""Check CLI argument validation without customer data or a retrieval index."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("system", ["agent", "simple", "trivial"])
@pytest.mark.parametrize("blank", ["", "  \t\n", "\u00a0"])
def test_blank_text_returns_usage_error_before_system_setup(system, blank):
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/03_run_agent.py"), "--system", system, "--text", blank],
        env={},
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )

    assert result.returncode == 2, result.stderr
    assert "--text: must contain non-whitespace characters" in result.stderr
    assert not result.stdout
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize(
    ("args", "code", "error"),
    [
        (["--help"], 0, None),
        (["--text", " "], 2, "--text: must contain non-whitespace characters"),
        (["--system", "invalid", "--text", "test"], 2, "--system: invalid choice: 'invalid'"),
    ],
)
def test_argument_handling_without_site_packages(args, code, error):
    result = subprocess.run(
        [sys.executable, "-I", "-S", str(ROOT / "scripts/03_run_agent.py"), *args],
        env={},
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == code, result.stderr
    assert "Traceback" not in result.stderr
    if error is None:
        assert "--text" in result.stdout
    else:
        assert error in result.stderr
        assert not result.stdout
