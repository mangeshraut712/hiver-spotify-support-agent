"""Offline smoke test for the CLI in a fresh checkout."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_trivial_cli_does_not_require_retrieval_index(tmp_path):
    (tmp_path / "scripts").mkdir()
    shutil.copy(ROOT / "scripts" / "03_run_agent.py", tmp_path / "scripts")
    shutil.copytree(ROOT / "src", tmp_path / "src", ignore=shutil.ignore_patterns("__pycache__"))

    result = subprocess.run(
        [sys.executable, "scripts/03_run_agent.py", "--system", "trivial", "--text", "Offline demo"],
        cwd=tmp_path,
        env={"PATH": os.defpath, "AGENT_REPLY_MODE": "compose", "HOME": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    output = json.loads(result.stdout)
    assert output["intent"] == "other"
    assert output["decision"] == "escalate"
    assert output["retrieved_ids"] == []
    assert not (tmp_path / "data").exists()
