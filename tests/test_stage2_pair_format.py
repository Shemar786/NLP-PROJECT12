import json
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stage2_study import SCORES, parse_pair_choices


class PairFormatTests(unittest.TestCase):
    def test_explicit_choices(self):
        expected = dict.fromkeys(SCORES, 'TIE')
        self.assertEqual(parse_pair_choices('```json\n' + json.dumps(expected) + '\n```'), expected)
        self.assertEqual(parse_pair_choices('TIE: empathy, appropriateness, helpfulness, overall_quality'), expected)

    def test_numeric_or_incomplete_are_not_preferences(self):
        self.assertIsNone(parse_pair_choices(json.dumps({s: {'A': 4, 'B': 3} for s in SCORES})))
        self.assertIsNone(parse_pair_choices('{"empathy":"A"}'))
        self.assertIsNone(parse_pair_choices('These replies are probably tied.'))


if __name__ == '__main__':
    unittest.main()
