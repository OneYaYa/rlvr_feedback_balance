"""REMOTE integration contract: real TRL loss on a random tiny CPU Qwen2, no downloads.

This verifies microbatch gradient equivalence against the full-bank gradient,
including a masked-out response and unequal completion lengths.
"""
import tempfile
import unittest
import torch
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import Qwen2Config, Qwen2ForCausalLM, PreTrainedTokenizerFast
from trl import GRPOConfig, GRPOTrainer
from llm.advantages import shape_advantages
from llm.common import ARMS
from llm.model import loss_batch


class TRLContract(unittest.TestCase):
    def test_real_loss_microbatch_gradient_matches_full_rollout(self):
        torch.manual_seed(7)
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(WordLevel({"<pad>": 0, "<eos>": 1, "<unk>": 2}, unk_token="<unk>")),
            pad_token="<pad>", eos_token="<eos>", unk_token="<unk>")
        model = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64,
            attention_dropout=0.0, pad_token_id=0, eos_token_id=1, use_cache=False))
        pairs = [(torch.tensor([3, 4]), torch.tensor([5, 1])),
                 (torch.tensor([3, 4]), torch.tensor([6, 7, 1])),
                 (torch.tensor([3, 4]), torch.tensor([8, 1])),
                 (torch.tensor([3, 4]), torch.tensor([9, 10, 11, 1])),
                 (torch.tensor([3, 4]), torch.tensor([12, 1])),
                 (torch.tensor([3, 4]), torch.tensor([13, 14, 1]))]
        with tempfile.TemporaryDirectory() as temp:
            args = GRPOConfig(output_dir=temp, use_cpu=True, bf16=False, fp16=False,
                              per_device_train_batch_size=1, gradient_accumulation_steps=6,
                              num_generations=6, max_completion_length=8, scale_rewards=False,
                              loss_type="dr_grpo", beta=0.0, num_iterations=1,
                              temperature=1.0, top_k=0, top_p=1.0,
                              disable_dropout=True, report_to=[], max_steps=1)
            trainer = GRPOTrainer(model=model, args=args, processing_class=tokenizer,
                                  train_dataset=Dataset.from_list([{"prompt": "q"}]),
                                  reward_funcs=lambda completions, **kw: [0.] * len(completions))
            for arm in ARMS:
                _, b, _ = shape_advantages([1, 0, 1, 0, 1, 0], 6, arm)
                model.zero_grad(set_to_none=True)
                full = trainer.compute_loss(model, loss_batch(pairs, b, tokenizer, device="cpu"))
                expected_loss = -sum(float(b[i]) * len(pair[1]) for i, pair in enumerate(pairs)) / (6 * 8)
                self.assertAlmostEqual(float(full.detach()), expected_loss, places=6)
                full.backward()
                reference = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
                model.zero_grad(set_to_none=True)
                for i in range(6):
                    loss = trainer.compute_loss(model, loss_batch(pairs[i:i + 1], b[i:i + 1], tokenizer, device="cpu"))
                    (loss / 6).backward()
                for n, p in model.named_parameters():
                    if n in reference:
                        torch.testing.assert_close(p.grad, reference[n], atol=2e-6, rtol=2e-4)
                trainer.log({"contract_arm": arm})


if __name__ == "__main__":
    unittest.main()
