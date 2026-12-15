"""Offline smoke test for the CLI in a fresh checkout."""

import json
import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_trivial_cli_does_not_require_retrieval_index(tmp_path):
    (tmp_path / "scripts").mkdir()
    shutil.copy(ROOT / "scripts" / "03_run_agent.py", tmp_path / "scripts")
    shutil.copytree(
        ROOT / "src/spotify_agent",
        tmp_path / "src/spotify_agent",
        ignore=shutil.ignore_patterns("__pycache__"),
    )

    result = subprocess.run(
        [
            sys.executable,
            "scripts/03_run_agent.py",
            "--system",
            "trivial",
            "--text",
            "Offline demo",
        ],
        cwd=tmp_path,
        env={"PATH": os.defpath, "HOME": str(tmp_path)},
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


def test_retrieval_modes_reuse_the_supplied_retriever(monkeypatch):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    get_system = runpy.run_path(str(ROOT / "scripts/03_run_agent.py"))["get_system"]
    retriever = object()
    for name in ("agent", "simple"):
        assert get_system(name, retriever=retriever).retriever is retriever
