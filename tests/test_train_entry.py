"""Remote regression: exercise train's data-loading path before any GPU/model work."""
from contextlib import nullcontext
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from llm import train as training
from llm.common import read_jsonl, write_jsonl


class StopBeforeModel(Exception):
    """Sentinel raised at the boundary to model loading."""


class TrainEntry(unittest.TestCase):
    def test_training_reads_jsonl_before_loading_model(self):
        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp)
            records = [{"prompt_id": "training-entry-regression"}]
            write_jsonl(data / "train.jsonl", records)
            with (patch.object(training, "verify_data", return_value={'split_seed': 42, 'dataset_sha': 'fixture'}),
                  patch.object(training, "read_json", return_value={'dataset_sha': 'fixture'}),
                  patch.object(training, "metadata", return_value={'versions': {}}),
                  patch.object(training, "code_hashes", return_value={}),
                  patch.object(training, "run_context", return_value=nullcontext(data / "run")),
                  patch.object(training, "load_model", side_effect=StopBeforeModel) as load_model,
                  patch.object(training, "read_jsonl", wraps=read_jsonl) as reader):
                with self.assertRaises(StopBeforeModel):
                    training.train({'split_seed': 42, 'limit_train_questions': None,
                                    'num_train_epochs': 1, 'prompts_per_rollout': 8,
                                    'max_rollout_batches': None}, data, data, data / "run", "mixed")
                reader.assert_called_once_with(data / "train.jsonl")
                load_model.assert_called_once()


if __name__ == "__main__":
    unittest.main()
