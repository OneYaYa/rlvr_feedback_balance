"""Remote CPU protocol regression; temporary fixtures are not experiment results."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
from safetensors.torch import save_file
from llm.common import read_json, write_json, write_jsonl
from llm.verify_resume import verify_resume


def checkpoint_fixture(run, batch, boundary, adapter_offset=0, optimizer_offset=0):
    cp = run / "checkpoints" / f"batch-{batch:06d}"
    (cp / "adapter").mkdir(parents=True)
    progress = {"rollout_batches": batch, "optimizer_steps": batch, "skipped_steps": 0,
                "generated_responses": batch, "generated_tokens": 0, "initial_adapter_hash": "test-fixture",
                "initial_environment": {"command": ["fixture", "--batches", str(boundary)]}}
    state = {"identity": {"purpose": "smoke"}, "progress": progress,
             "optimizer": {"state": {0: {"step": torch.tensor(batch + optimizer_offset)}}},
             "scheduler": {"last_epoch": batch}, "rng": {"fixture": torch.tensor([7, 8])},
             "sampler": {"cursor": batch}}
    torch.save(state, cp / "training_state.pt")
    save_file({"fixture.weight": torch.tensor([float(batch + adapter_offset)])}, cp / "adapter/adapter_model.safetensors")
    write_jsonl(cp / "responses.jsonl", [{"test_fixture_batch": batch}])
    (cp / "COMMITTED").write_text("unit test fixture\n")


class RecoveryProtocol(unittest.TestCase):
    def make_runs(self, directory, mismatch=None):
        left, right = directory / "continuous", directory / "resumed"
        left.mkdir()
        right.mkdir()
        write_json(left / "status.json", {"status": "completed", "attempt": 1})
        write_json(right / "status.json", {"status": "completed", "attempt": 2})
        for batch in (1, 2, 3):
            checkpoint_fixture(left, batch, 3)
            checkpoint_fixture(right, batch, 2, adapter_offset=int(batch == mismatch),
                               optimizer_offset=int(batch == 3 and mismatch is not None))
        return left, right

    def test_identical_checkpoints_pass(self):
        with tempfile.TemporaryDirectory() as temp, patch("llm.common.metadata", return_value={"unit_test": True}):
            root = Path(temp)
            left, right = self.make_runs(root)
            out = root / "verification"
            verify_resume(left, right, out)
            report = read_json(out / "verification.json")
            self.assertEqual(report["resume_equivalence"], "passed")
            self.assertEqual(report["checked_batches"], [1, 2, 3])

    def test_prefix_failure_is_reported_before_final_optimizer_mismatch(self):
        with tempfile.TemporaryDirectory() as temp, patch("llm.common.metadata", return_value={"unit_test": True}):
            root = Path(temp)
            left, right = self.make_runs(root, mismatch=2)
            out = root / "verification"
            with self.assertRaisesRegex(AssertionError, "batch=2, phase=pre_resume_prefix"):
                verify_resume(left, right, out)
            report = read_json(out / "verification.json")
            self.assertEqual(report["resume_equivalence"], "failed")
            self.assertEqual(report["first_mismatching_batch"], 2)
            self.assertEqual(read_json(out / "status.json")["status"], "failed")

    def test_continuation_mismatch_stays_failed(self):
        with tempfile.TemporaryDirectory() as temp, patch("llm.common.metadata", return_value={"unit_test": True}):
            root = Path(temp)
            left, right = self.make_runs(root, mismatch=3)
            out = root / "verification"
            with self.assertRaisesRegex(AssertionError, "batch=3, phase=continuation_or_unknown_boundary"):
                verify_resume(left, right, out)
            self.assertEqual(read_json(out / "verification.json")["resume_equivalence"], "failed")


if __name__ == "__main__":
    unittest.main()
