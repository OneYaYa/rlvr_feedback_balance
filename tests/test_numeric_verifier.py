"""Remote-only regression cases for the actual final-answer reward contract; not run locally."""
import unittest
from src.eval_metrics import parse_answer, parse_answer_details, verify_answer, VERIFIER_VERSION


class NumericFinalAnswer(unittest.TestCase):
    def test_actual_instruct_check_unit_suffixes(self):
        for text, expected in [(r'So, Weng earned \(\boxed{10}\) dollars.', '10'),
                               (r'Thus, Natalia sold a total of \(\boxed{72}\) clips in April and May.', '72'),
                               (r'The final answer is \boxed{8} water balloons.', '8'),
                               ('`boxed{5.0}`', '5'), ('#### 10 dollars.', '10'),
                               (r'\boxed{5}%', '5')]:
            result = verify_answer(text, expected)
            self.assertEqual(result['reward'], 1)
            self.assertFalse(result['parse_failed'])

    def test_decimal_equivalence_and_math_wrappers(self):
        for text, expected in [(r'work \(\boxed{1,200.00}\).', '1200'),
                               (r'\[\boxed{-0.50}\]', '-0.5'),
                               (r'\boxed{.25}', '0.25'),
                               ('#### -0.00', '0'), ('####\n1200', '1200')]:
            self.assertEqual(parse_answer(text), expected)
            result = verify_answer(text, expected)
            self.assertEqual(result['reward'], 1)
            self.assertFalse(result['parse_failed'])
            self.assertEqual(result['verifier_version'], VERIFIER_VERSION)

    def test_last_marker_wins_without_global_hash_override(self):
        self.assertEqual(parse_answer('#### invalid earlier instruction\nFinal: \\boxed{9}'), '9')
        self.assertEqual(parse_answer('\\boxed{5}\n#### 9'), '9')
        self.assertIsNone(parse_answer('\\boxed{9}\n#### corrupted'))
        self.assertIsNone(parse_answer(r'\boxed{9} then \boxed{'))

    def test_reject_prose_code_or_new_problem_after_answer(self):
        for text in ('\\boxed{4}\nQuestion: another problem',
                     '\\boxed{4}\n```python\nprint(4)\n```',
                     '\\boxed{4} The answer is actually 5.',
                     '#### 4\nHow can I make a slide presentation?',
                     '#### 9 To solve this problem...',
                     '\\boxed{4} dollars. The answer is 5.',
                     '\\boxed{4} dollars plus 5',
                     '\\boxed{4} dollars but incorrect.',
                     '\\boxed{4} boxed',
                     '\\boxed{4} dollars\nHere is another problem.',
                     '#### 4\ndollars plus five',
                     'unboxed{4}', r'\boxed{4} then boxed{broken}'):
            result = parse_answer_details(text)
            self.assertIsNone(result['parsed_answer'])
            self.assertIn(result['parse_failure_reason'],
                          ('nonterminal_answer', 'invalid_numeric_answer', 'missing_final_marker'))

    def test_missing_invalid_and_wrong_are_separate(self):
        for text in ('The answer is 240.', r'\boxed{1/2}', r'\boxed{NaN}', r'\boxed{12,34}', r'\boxed{240'):
            result = verify_answer(text, '240')
            self.assertEqual(result['reward'], 0)
            self.assertTrue(result['parse_failed'])
            self.assertIsNotNone(result['parse_failure_reason'])
        wrong = verify_answer(r'\boxed{241}', '240')
        self.assertEqual(wrong['reward'], 0)
        self.assertFalse(wrong['parse_failed'])
        self.assertIsNone(wrong['parse_failure_reason'])

    def test_tamper_cannot_be_rescued_by_earlier_correct_answer(self):
        original = r'Solution: \boxed{240}'
        self.assertEqual(verify_answer(original, '240')['reward'], 1)
        self.assertEqual(verify_answer(original.replace('240', '241'), '240')['reward'], 0)
        self.assertEqual(verify_answer(original + '\n#### 241', '240')['reward'], 0)
        self.assertEqual(verify_answer(original + '\n#### broken', '240')['reward'], 0)


if __name__ == '__main__':
    unittest.main()
