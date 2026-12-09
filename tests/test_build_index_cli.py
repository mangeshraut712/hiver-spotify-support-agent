"""Exercise the index builder from a repo containing only synthetic data."""

import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class BuildIndexCLI(unittest.TestCase):
    def run_index(self, include_training_pair: bool):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        project = Path(folder.name)
        (project / "scripts").mkdir()
        (project / "eval/golden").mkdir(parents=True)
        index = project / "data/processed/index"
        index.mkdir(parents=True)
        shutil.copy(ROOT / "scripts/02_build_index.py", project / "scripts")
        shutil.copytree(ROOT / "src", project / "src")
        with (index.parent / "spotify_pairs.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(
                ["pair_id", "customer_tweet_id", "customer_author_id", "customer_text", "brand_reply_text"]
            )
            writer.writerow(("held", "message-1", "author-a", "archived fixture", "synthetic reply"))
            writer.writerow(("same-author", "message-2", "author-a", "another fixture", "synthetic reply"))
            if include_training_pair:
                writer.writerow(("train", "message-3", "author-b", "new playlist fixture", "synthetic reply"))
        (project / "eval/golden/golden.jsonl").write_text(
            '{"customer_tweet_id":"message-1","customer_text":"archived fixture"}\n',
            encoding="utf-8",
        )
        (index / "corpus.csv").write_text("previous corpus\n", encoding="utf-8")
        (index / "meta.json").write_text('{"size":2}\n', encoding="utf-8")
        result = subprocess.run(
            [sys.executable, "scripts/02_build_index.py"],
            cwd=project,
            env={"PATH": os.defpath, "HOME": str(project), "PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        return result, index

    def test_all_pairs_held_out_keeps_previous_index_and_explains_error(self):
        result, index = self.run_index(include_training_pair=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("No training pairs remain after excluding the golden set", result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertEqual((index / "corpus.csv").read_text(encoding="utf-8"), "previous corpus\n")
        self.assertEqual((index / "meta.json").read_text(encoding="utf-8"), '{"size":2}\n')

    def test_build_still_excludes_the_held_out_author(self):
        result, index = self.run_index(include_training_pair=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        with (index / "corpus.csv").open(encoding="utf-8", newline="") as handle:
            pair_ids = [row["pair_id"] for row in csv.DictReader(handle)]
        self.assertEqual(pair_ids, ["train"])
        self.assertEqual(json.loads((index / "meta.json").read_text(encoding="utf-8"))["size"], 1)
