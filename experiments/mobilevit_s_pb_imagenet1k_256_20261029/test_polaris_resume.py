import os
import shutil
import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent
HELPER = ROOT / "polaris_resume.sh"


@unittest.skipUnless(shutil.which("bash"), "bash is unavailable")
class PolarisResumeTests(unittest.TestCase):
    def run_helper(self, value):
        environment = os.environ.copy()
        if value is None:
            environment.pop("RESUME", None)
        else:
            environment["RESUME"] = value
        try:
            return subprocess.run(
                ["bash", "-c", 'set -euo pipefail; source "$1"; resolve_resume_flag; printf "%s" "${RESUME_FLAG[*]}"', "bash", str(HELPER)],
                cwd=ROOT, env=environment, capture_output=True, text=True, check=False,
            )
        except OSError as error:
            self.skipTest(f"bash cannot be executed: {error}")

    def test_unset_resume_starts_fresh(self):
        result = self.run_helper(None)
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")

    def test_zero_resume_starts_fresh(self):
        result = self.run_helper("0")
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")

    def test_one_resume_enables_resume(self):
        result = self.run_helper("1")
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "--resume")

    def test_invalid_resume_is_rejected(self):
        result = self.run_helper("true")
        self.assertEqual(result.returncode, 2)
        self.assertIn("RESUME must be unset, 0, or 1", result.stderr)


if __name__ == "__main__":
    unittest.main()
