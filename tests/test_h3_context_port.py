"""Run isolated H3 regression checks without polluting other tests' ComfyUI stubs."""

import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class H3ContextPortTests(unittest.TestCase):
    def test_ported_behaviour(self):
        for script in sorted((ROOT / "tests" / "h3_context_port").glob("check_*.py")):
            with self.subTest(script=script.name):
                result = subprocess.run(
                    [sys.executable, "-B", str(script)],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
