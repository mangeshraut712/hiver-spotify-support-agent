"""Offline candidate-sampler checks with an isolated synthetic CSV."""

import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run_sampler(project, rows):
    (project / "scripts").mkdir()
    (project / "data/processed").mkdir(parents=True)
    shutil.copy(ROOT / "scripts/06_sample_golden_candidates.py", project / "scripts")
    shutil.copytree(ROOT / "src/spotify_agent", project / "src/spotify_agent")
    with (project / "data/processed/spotify_pairs.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["pair_id", "customer_tweet_id", "customer_text", "brand_reply_text"])
        writer.writerows(rows)
    output = project / "candidates.jsonl"
    output.write_text('{"id":"previous"}\n', encoding="utf-8")

    result = subprocess.run(
        [sys.executable, "scripts/06_sample_golden_candidates.py", "--out", str(output)],
        cwd=project,
        env={"PATH": os.defpath, "HOME": str(project), "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    return result, output


@pytest.mark.parametrize("rows", [[], [("a", "one", "Hi", "Synthetic reply")]])
def test_no_eligible_rows_preserves_existing_output(tmp_path, rows):
    result, output = run_sampler(tmp_path, rows)
    assert result.returncode != 0
    assert "No candidates were sampled" in result.stderr
    assert "more than 5 characters" in result.stderr
    assert "Traceback" not in result.stderr
    assert output.read_text(encoding="utf-8") == '{"id":"previous"}\n'


def test_eligible_row_still_replaces_output(tmp_path):
    result, output = run_sampler(
        tmp_path, [("a", "one", "Synthetic offline message", "Synthetic reply")]
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(output.read_text(encoding="utf-8"))["id"] == "a"
