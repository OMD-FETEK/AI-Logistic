"""Regression tests for the notebook 09 watchdog. No synthesis or 30 s sleeps."""

import sys
import tempfile
import unittest
from concurrent.futures import wait as real_wait
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import synthesis as s


class TestProgress(unittest.TestCase):
    def test_idle_poll_then_finish(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            uid = "11b-hadamard-v2-012345"
            log = root / "state" / uid[-3:] / (uid + ".bp.log")
            log.parent.mkdir(parents=True)
            polls = iter([True, True, False])

            def wait(fs, **kwargs):
                if next(polls):
                    if log.exists():
                        log.unlink()  # A worker may remove its log while being polled.
                    else:
                        log.write_text("48 12 42 1.00\n")
                    return set(), set(fs)
                return real_wait(fs, **kwargs)

            with (
                patch.object(s, "DATA", root),
                patch.object(s, "RESULT", root),
                patch("protocol.RESULT", root),
                patch.object(s, "WORKERS", 1),
                patch.object(s, "wait", wait),
                patch.object(s, "tqdm") as bar,
                patch.object(s, "one", return_value={"id": uid, "gates": 400}),
            ):
                jobs = s.pd.DataFrame({"id": [uid]})
                result = s.run_jobs(jobs, "bp", "bp")
                self.assertEqual(result.id.tolist(), [uid])
                progress = bar.return_value.__enter__.return_value
                progress.set_postfix_str.assert_any_call("active gate 012345@48")
                self.assertTrue((root / "E4_bp_gates.csv").is_file())
