"""Remote CPU tests. No pretrained model, dataset download or generated metrics."""
import copy
from types import SimpleNamespace
import unittest
import numpy as np
import torch
from llm.advantages import shape_advantages
from llm.common import ARMS, FIXED_HALF_BASELINE
from llm.model import loss_batch, prompt_text
from llm.train import PromptSampler
from src.eval_metrics import (canonical_number, parse_answer, gold_answer,
                              estimate_pass_at_k, paired_prompt_bootstrap)


class ProposalMathematics(unittest.TestCase):
    def test_instruct_prompt_has_only_fixed_system_and_question(self):
        calls = []
        def render(messages, tokenize, add_generation_prompt):
            calls.append((messages, tokenize, add_generation_prompt))
            return '<system>' + messages[0]['content'] + '<user>' + messages[1]['content'] + '<assistant>'
        tok = SimpleNamespace(apply_chat_template=render)
        c = {'system_prompt': 'Reason briefly; end with a boxed decimal.', 'prompt': '{question}'}
        row = {'question': 'How many apples?', 'gold': 'SECRET_GOLD', 'gold_raw': 'SECRET_REFERENCE'}
        text = prompt_text(c, tok, row['question'])
        self.assertEqual(calls[0], ([{'role': 'system', 'content': c['system_prompt']},
                                    {'role': 'user', 'content': row['question']}], False, True))
        self.assertTrue(text.endswith('<assistant>'))
        self.assertNotIn(row['gold'], text)
        self.assertNotIn(row['gold_raw'], text)

    def test_polarity_without_rescaling(self):
        r = [1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 0, 0, 0]
        expected = torch.tensor([.75, -.25, -.25, -.25, .25, .25, .25, -.75, 0, 0, 0, 0, 0, 0, 0, 0])
        weights = {"psr": 1.0, "mix75": 0.75, "mixed": 0.5, "mix25": 0.25, "nsr": 0.0}
        for arm, positive in weights.items():
            a, b, stats = shape_advantages(r, 4, arm)
            torch.testing.assert_close(a, expected)
            self.assertEqual(stats['rescale'], 1.0)
            torch.testing.assert_close(b.abs().mean(), a.abs().mean() * 0.5)
            self.assertFalse(b.requires_grad)
            self.assertEqual(stats["zero_signal_groups"], 2)
            if arm == "psr":
                torch.testing.assert_close(b, a.clamp(min=0))
                self.assertTrue(bool((b >= 0).all()))
                self.assertGreater(float(b.mean()), 0)  # Explicitly NOT recentered.
                self.assertTrue(bool((b[a <= 0] == 0).all()))
            elif arm == "nsr":
                torch.testing.assert_close(b, a.clamp(max=0))
                self.assertTrue(bool((b <= 0).all()))
                self.assertLess(float(b.mean()), 0)
            else:
                torch.testing.assert_close(positive * a.clamp(min=0) + (1 - positive) * a.clamp(max=0), b)

    def test_all_correct_and_all_wrong_have_no_signal(self):
        for arm in ARMS:
            for r in ([0] * 8, [1] * 8, [0] * 4 + [1] * 4):
                a, b, stats = shape_advantages(r, 4, arm)
                self.assertFalse(stats["has_signal"])
                self.assertEqual(stats['rescale'], 1.0)
                self.assertEqual(float(a.abs().sum() + b.abs().sum()), 0)
                self.assertEqual(stats["zero_signal_groups"], 2)

    def test_bad_rewards_rejected(self):
        for r in ([], [0, 1, 0], [.5, 1, 0, 1], [float("nan")] * 4):
            with self.assertRaises(ValueError):
                shape_advantages(r, 4, "psr")

    def test_fixed_baseline_preserves_signal_in_homogeneous_groups(self):
        rewards = [1] * 6 + [0] * 6 + [1, 0, 0, 0, 0, 0]
        centered, _, control = shape_advantages(rewards, 6, "mixed")
        a, b, fixed = shape_advantages(rewards, 6, "mixed", FIXED_HALF_BASELINE)
        expected = torch.tensor(rewards, dtype=torch.float32) - 0.5
        torch.testing.assert_close(a, expected)
        torch.testing.assert_close(b, expected * 0.5)
        torch.testing.assert_close(centered[:12], torch.zeros(12))
        self.assertEqual(control["zero_signal_groups"], 2)
        self.assertEqual(fixed["zero_signal_groups"], 0)
        self.assertTrue(fixed["has_signal"])
        for homogeneous in ([1] * 6, [0] * 6):
            _, _, stats = shape_advantages(homogeneous, 6, "mixed", FIXED_HALF_BASELINE)
            self.assertTrue(stats["has_signal"])

    def test_padding_masks_keep_eos_when_pad_equals_eos(self):
        pairs = [(torch.tensor([2, 3]), torch.tensor([7, 0])),
                 (torch.tensor([4]), torch.tensor([9]))]
        batch = loss_batch(pairs, torch.tensor([.5, -.5]), SimpleNamespace(pad_token_id=0), device="cpu")
        self.assertEqual(batch["prompt_ids"].tolist(), [[2, 3], [0, 4]])
        self.assertEqual(batch["prompt_mask"].tolist(), [[1, 1], [0, 1]])
        self.assertEqual(batch["completion_mask"].tolist(), [[1, 1], [1, 0]])

    def test_numeric_checker(self):
        for text, expected in [("1,200.00", "1200"), ("-0.50", "-0.5"), (".25", "0.25"), ("-0", "0")]:
            self.assertEqual(canonical_number(text), expected)
            self.assertEqual(parse_answer("work \\boxed{" + text + "}"), expected)
        for text in ("answer is 5", r"\boxed{1/2}", r"\boxed{NaN}", r"\boxed{12,34}",
                     r"\boxed{5} then \boxed{", r"\boxed{five}"):
            self.assertIsNone(parse_answer(text))
        self.assertEqual(gold_answer("reference work #### -1,200"), "-1200")
        self.assertEqual(parse_answer('work\n#### -1,200.00'), '-1200')
        self.assertIsNone(parse_answer('#### 5\n#### tampered'))

    def test_pass_and_paired_bootstrap(self):
        self.assertEqual(estimate_pass_at_k(4, 1, 1), .25)
        self.assertEqual(estimate_pass_at_k(4, 1, 2), .5)
        self.assertEqual(estimate_pass_at_k(4, 1, 4), 1)
        self.assertEqual(estimate_pass_at_k(4, 0, 4), 0)
        a = [{"prompt_id": "a", "pass1": .25}, {"prompt_id": "b", "pass1": .5}]
        b = [{"prompt_id": "b", "pass1": .75}, {"prompt_id": "a", "pass1": .5}]
        ci = paired_prompt_bootstrap(a, b, seed=1, replicates=20)
        self.assertEqual(ci["mean_b_minus_a"], .25)
        self.assertEqual(ci["lower"], .25)
        self.assertEqual(ci["upper"], .25)
        with self.assertRaises(ValueError):
            paired_prompt_bootstrap(a, b[:1])

    def test_sampler_resume_across_epoch_boundary(self):
        original = PromptSampler(7, 42)
        first = original.take(5)
        self.assertEqual(len(set(first)), 5)
        state = copy.deepcopy(original.state_dict())
        self.assertEqual(len(original.take(20)), 2)
        expected = original.take(20)
        resumed = PromptSampler(7, 999)
        resumed.load_state_dict(state)
        self.assertEqual(len(resumed.take(20)), 2)
        self.assertEqual(expected, resumed.take(20))


if __name__ == "__main__":
    unittest.main()
