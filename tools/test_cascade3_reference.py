"""tools/fork/cascade3_reference.py --self-test, as a pytest case (the script's own self-test mode; needs numpy, skips without it)."""
import subprocess
import sys
import unittest
from pathlib import Path

TOOL = Path(__file__).resolve().parent / "fork" / "cascade3_reference.py"

try:
    import numpy  # noqa: F401
    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False


@unittest.skipUnless(HAVE_NUMPY, "numpy is not installed")
class SelfTest(unittest.TestCase):
    def test_self_test_passes(self):
        r = subprocess.run([sys.executable, str(TOOL), "--self-test"], capture_output=True, text=True, timeout=600)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("all self-tests passed", r.stdout)


if __name__ == "__main__":
    unittest.main()
