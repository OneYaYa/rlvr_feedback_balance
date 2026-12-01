"""Remote CPU/CUDA contract tests; no models or dataset downloads."""
import unittest
import torch
from transformers import TemperatureLogitsWarper, TopPLogitsWarper
from llm.model import configure_runtime, sampling_processors


class SamplingContract(unittest.TestCase):
    def test_temperature_then_top_p_matches_reference_on_cpu(self):
        logits = torch.tensor([[3.0, -2.0, 0.4, 1.2, -0.5], [0.0, 0.3, 2.0, -1.0, 1.0]])
        ids = torch.tensor([[1, 2], [2, 3]])
        for temperature, top_p in ((1.0, 1.0), (0.8, 0.95), (0.8, 0.5), (1.0, 0.95)):
            reference = TemperatureLogitsWarper(temperature)(ids, logits.clone())
            if top_p < 1:
                reference = TopPLogitsWarper(top_p)(ids, reference)
            actual = sampling_processors(temperature, top_p)(ids, logits.clone())
            torch.testing.assert_close(actual, reference, atol=0, rtol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA sampling contract requires a remote GPU")
    def test_top_p_works_under_strict_cuda_determinism(self):
        configure_runtime()
        original = torch.tensor([[3.0, -2.0, 0.4, 1.2, -0.5], [0.0, 0.3, 2.0, -1.0, 1.0]])
        ids = torch.tensor([[1, 2], [2, 3]])
        reference = TopPLogitsWarper(0.95)(ids, TemperatureLogitsWarper(0.8)(ids, original))
        actual = sampling_processors(0.8, 0.95)(ids.cuda(), original.cuda()).cpu()
        self.assertTrue(torch.are_deterministic_algorithms_enabled())
        torch.testing.assert_close(torch.isneginf(actual), torch.isneginf(reference))
        torch.testing.assert_close(actual, reference, atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
