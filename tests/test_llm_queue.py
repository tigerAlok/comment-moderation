"""Tests for the LLM mock reviewer, cost estimate, and human queue.

Run:  python -m unittest tests.test_llm_queue -v
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.human_queue import enqueue, load_queue
from src.llm_review import estimate_cost_usd, mock_review, review_comment


class TestMockReviewer(unittest.TestCase):
    def test_mock_threat(self):
        self.assertEqual(mock_review("I will kill you")["label"], "threat")

    def test_mock_slur(self):
        self.assertEqual(mock_review("you stupid faggot")["label"], "identity_attack")

    def test_mock_identity_benign(self):
        # Neutral identity mention should be safe in the mock (context-aware).
        self.assertEqual(mock_review("gay people deserve equal rights")["label"], "safe")

    def test_mock_insult(self):
        self.assertEqual(mock_review("you are an idiot")["label"], "insult")

    def test_default_is_mock(self):
        res = review_comment("thanks!")
        self.assertEqual(res["source"], "mock")

    def test_api_without_key_raises(self):
        with self.assertRaises(ValueError):
            review_comment("hello", use_api=True, api_key="")

    def test_result_fields(self):
        res = mock_review("hello there")
        for key in ["label", "reason", "source", "input_tokens", "output_tokens", "latency_ms"]:
            self.assertIn(key, res)


class TestCost(unittest.TestCase):
    def test_cost_positive_and_scales(self):
        one = estimate_cost_usd(200, 50)
        self.assertGreater(one, 0)
        self.assertAlmostEqual(estimate_cost_usd(2000, 500), one * 10, places=9)


class TestHumanQueue(unittest.TestCase):
    def test_enqueue_and_dedupe(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "queue.csv"
            rec = {"id": "abc", "comment_text": "x", "label": "threat",
                   "source": "mock", "reason": "r"}
            enqueue([rec], path=path)
            enqueue([rec], path=path)  # same id -> should not duplicate
            df = load_queue(path)
            self.assertEqual(len(df), 1)
            self.assertEqual(df.iloc[0]["risk_level"], "high")


if __name__ == "__main__":
    unittest.main()
