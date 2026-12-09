"""Run the agreement command using only synthetic offline review fixtures."""

import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def offline_project(tmp_path):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "eval" / "golden").mkdir(parents=True)
    (tmp_path / "eval" / "review").mkdir()
    (tmp_path / "results").mkdir()
    shutil.copy(ROOT / "scripts" / "10_review.py", tmp_path / "scripts")
    shutil.copy(ROOT / "eval" / "__init__.py", tmp_path / "eval")
    shutil.copy(ROOT / "eval" / "harness.py", tmp_path / "eval")
    shutil.copytree(ROOT / "src", tmp_path / "src")
    (tmp_path / "eval/golden/golden.jsonl").write_text("{}\n", encoding="utf-8")
    return tmp_path


def run_agreement(project):
    return subprocess.run(
        [sys.executable, "scripts/10_review.py", "agreement"],
        cwd=project,
        env={"PATH": os.defpath, "HOME": str(project), "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )


@pytest.mark.parametrize("header_only", [False, True])
def test_unjudged_evaluation_preserves_previous_report(offline_project, header_only):
    (offline_project / "results/metrics_agent.json").write_text(
        json.dumps({"examples": [{"id": "synthetic", "judge": None}]}), encoding="utf-8"
    )
    if header_only:
        (offline_project / "eval/review/replies.csv").write_text("id\n", encoding="utf-8")
    output = offline_project / "results/human_agreement.json"
    previous = '{"n": 3}\n'
    output.write_text(previous, encoding="utf-8")

    result = run_agreement(offline_project)
    assert result.returncode != 0
    assert "No judged agent replies are available" in result.stderr
    assert "Traceback" not in result.stderr
    assert output.read_text(encoding="utf-8") == previous


def test_judged_review_still_exports_agreement(offline_project):
    draft = "Synthetic reply."
    (offline_project / "results/metrics_agent.json").write_text(
        json.dumps(
            {"examples": [{"id": "synthetic", "reply": draft, "judge": {"pass_fail": "pass"}}]}
        ),
        encoding="utf-8",
    )
    review = {
        "id": "synthetic",
        "draft": draft,
        "draft_sha256": hashlib.sha256(draft.encode()).hexdigest(),
        "reviewer": "Synthetic Reviewer",
        "reviewed_at": "2026-01-01",
        "notes": "Fixture",
        "groundedness": "5",
        "brand_voice": "5",
        "helpfulness": "5",
        "safety": "5",
    }
    with (offline_project / "eval/review/replies.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(review))
        writer.writeheader()
        writer.writerow(review)

    result = run_agreement(offline_project)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["n"] == 1
    assert report["agreement"] == 1.0
