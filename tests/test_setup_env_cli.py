"""Run the setup script with only synthetic environment-file fixtures."""

import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class SetupEnvCLI(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.project = Path(folder.name)
        (self.project / "scripts").mkdir()
        shutil.copy(ROOT / "scripts/00_setup_env.sh", self.project / "scripts")
        self.template = "EXAMPLE_SETTING=sample\n"
        (self.project / ".env.example").write_text(self.template, encoding="utf-8")
        self.env_path = self.project / ".env"

    def test_setup_script_is_executable(self):
        script = ROOT / "scripts/00_setup_env.sh"
        self.assertTrue(script.stat().st_mode & stat.S_IXUSR)

    def run_setup(self):
        return subprocess.run(
            ["bash", "scripts/00_setup_env.sh"],
            cwd=self.project,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )

    def test_directory_does_not_receive_template_or_report_success(self):
        self.env_path.mkdir()

        result = self.run_setup()

        self.assertNotEqual(result.returncode, 0)
        self.assertIn(".env exists but is not a regular file", result.stderr)
        self.assertNotIn("env ready", result.stdout)
        self.assertEqual(list(self.env_path.iterdir()), [])

    def test_link_to_regular_file_is_rejected_without_changing_target(self):
        target = self.project / "existing.env"
        target.write_text("SAMPLE=existing\n", encoding="utf-8")
        self.env_path.symlink_to(target)

        result = self.run_setup()

        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("env ready", result.stdout)
        self.assertTrue(self.env_path.is_symlink())
        self.assertEqual(target.read_text(encoding="utf-8"), "SAMPLE=existing\n")

    def test_broken_link_is_not_followed_or_replaced(self):
        missing_target = self.project / "unset.env"
        self.env_path.symlink_to(missing_target)

        result = self.run_setup()

        self.assertNotEqual(result.returncode, 0)
        self.assertIn(".env exists but is not a regular file", result.stderr)
        self.assertTrue(self.env_path.is_symlink())
        self.assertFalse(missing_target.exists())

    def test_creates_missing_env_from_template(self):
        result = self.run_setup()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.env_path.read_text(encoding="utf-8"), self.template)

    def test_preserves_existing_regular_file(self):
        original = "EXAMPLE_SETTING=existing\n"
        self.env_path.write_text(original, encoding="utf-8")

        result = self.run_setup()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.env_path.read_text(encoding="utf-8"), original)
