"""Remote artifact semantics tests. Temporary files contain no fabricated experiment scores."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from llm.common import run_context, read_json, read_jsonl, write_jsonl
from llm.summarize import summarize


class ArtifactState(unittest.TestCase):
    def test_interrupted_jsonl_write_never_publishes_partial_bank(self):
        def broken_rows():
            yield {"record": "first"}
            raise RuntimeError("interrupted serialization")
        with tempfile.TemporaryDirectory() as temp:
            destination = Path(temp) / "responses.jsonl"
            with self.assertRaisesRegex(RuntimeError, "interrupted serialization"):
                write_jsonl(destination, broken_rows())
            self.assertFalse(destination.exists())
            write_jsonl(destination, [{"record": "complete"}])
            self.assertEqual(read_jsonl(destination), [{"record": "complete"}])
            with self.assertRaises(FileExistsError):
                write_jsonl(destination, [{"record": "overwrite"}])
            self.assertEqual(read_jsonl(destination), [{"record": "complete"}])

    def test_lifecycle_failure_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temp, patch("llm.common.metadata", return_value={"test": True}):
            directory = Path(temp) / "run"
            with self.assertRaisesRegex(ValueError, "deliberate"):
                with run_context(directory, {"test": True}):
                    raise ValueError("deliberate test exception")
            self.assertEqual(read_json(directory / "status.json")["status"], "failed")
            with self.assertRaises(FileExistsError):
                with run_context(directory, {"test": True}):
                    self.fail("Existing run must not be replaced")
            with run_context(directory, {"test": True}, resume=True):
                self.assertEqual(read_json(directory / "status.json")["status"], "running")
            self.assertEqual(read_json(directory / "status.json")["status"], "completed")
            self.assertEqual(read_json(directory / "status-attempt-001.json")["status"], "failed")
            self.assertEqual(read_json(directory / "status-attempt-002.json")["status"], "completed")
            self.assertTrue((directory / "console-attempt-002.log").exists())

    def test_missing_results_stay_pending_and_null(self):
        with tempfile.TemporaryDirectory() as temp, patch("llm.common.metadata", return_value={"test": True}):
            out = Path(temp) / "summary"
            summarize(Path(temp) / 'no-experiments', Path(temp) / 'no-evaluations', out, 10)
            rows = read_json(out / "summary.json")['rows']
            self.assertEqual([row['model'] for row in rows], ['base', 'psr', 'mix75', 'mixed', 'mix25', 'nsr'])
            for row in rows:
                self.assertEqual(row["status"], "pending")
                self.assertIsNone(row["pass1"])
                self.assertIsNone(row["pass4"])
            self.assertTrue((out / "summary.csv").exists())

    def test_wrong_resume_config_does_not_replace_invocation_history(self):
        with tempfile.TemporaryDirectory() as temp, patch("llm.common.metadata", return_value={"test": True}):
            directory = Path(temp) / "run"
            with run_context(directory, {"identity": "original"}):
                pass
            with self.assertRaisesRegex(ValueError, "configuration differs"):
                with run_context(directory, {"identity": "different"}, resume=True):
                    self.fail("Mismatched resume should fail before mutation")
            self.assertFalse((directory / "invocation-002.json").exists())
            self.assertEqual(read_json(directory / "status.json")["attempt"], 1)


if __name__ == "__main__":
    unittest.main()
