"""Regression checks for GPU fallback, partial recovery, and resume."""
from pathlib import Path
import struct
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import reconstruct as runner


class ReconstructionTest(unittest.TestCase):
    def test_capacity_fallback_recovers_seed_and_retry_only_runs_missing_seed(self):
        events = []
        launched = []
        valid = struct.pack("<4sII", b"glTF", 2, 24) + b"x" * 12

        def fake_colab(*args, **kwargs):
            events.append(args)
            command = args[0]
            if command == "new":
                launched.append((args[2], args[4], args[5:]))
                if args[4] == "A100":
                    return CompletedProcess(args, 1, "", "Backend returned HTTP 503")
            elif command == "exec" and args[-1] == runner.WORKER and len(launched) == 2:
                return CompletedProcess(args, 1)
            elif command == "download" and args[-2].endswith(".glb"):
                partial = args[-1]
                partial.write_bytes(valid if args[-2].endswith("/42.glb") or len(launched) > 2 else valid[:18])
            return CompletedProcess(args, 0)

        with TemporaryDirectory() as folder, patch.object(runner, "colab", fake_colab):
            work = Path(folder)
            (work / "raw").mkdir()
            candidates = [(42, 45), (137, 60)]
            with self.assertRaisesRegex(RuntimeError, "Completed candidates"):
                runner.reconstruct("pal", work, candidates, ["A100", "T4"], 512, 4000)
            self.assertTrue(runner.valid_glb(work / "raw/pal-42.glb"))
            self.assertFalse((work / "raw/pal-137.glb").exists())
            self.assertEqual(launched[1][2], ("--high-mem",))
            self.assertIn(("stop", "-s", launched[1][0]), events)

            events.clear()
            runner.reconstruct("pal", work, candidates, ["T4"], 512, 4000)
            self.assertTrue(runner.valid_glb(work / "raw/pal-137.glb"))
            self.assertNotIn(f"{runner.REMOTE}/42.glb", [args[-2] for args in events if args[0] == "download"])
            self.assertIn(("stop", "-s", launched[2][0]), events)


if __name__ == "__main__":
    unittest.main()
