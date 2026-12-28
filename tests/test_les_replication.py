"""Check the task comparisons with the public records, without robot data."""

from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]


class TaskReplicationTest(unittest.TestCase):
    def test_task_limits(self):
        script = ROOT / "reproduction" / "les" / "section4" / "check_1228.py"
        run = subprocess.run(
            [sys.executable, str(script)], cwd=ROOT, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        self.assertEqual(run.returncode, 0, run.stdout)
        self.assertEqual(run.stdout.count("Lower/Mix"), 3)
        self.assertEqual(run.stdout.count("cost differences"), 3)
        self.assertEqual(run.stdout.count("savings and relative success"), 3)
