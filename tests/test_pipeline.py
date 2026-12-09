"""Tests for the end-to-end moderation pipeline (mock LLM, no queue writes).

Run:  python -m unittest tests.test_pipeline -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ml_model import MODEL_PATH
from src.pipeline import ALLOW_ACTION, HIDE_ACTION, HUMAN_ACTION, moderate

HAS_MODEL = MODEL_PATH.exists()
needs_model = unittest.skipUnless(HAS_MODEL, "trained model not found; run scripts/train_ml.py")


class TestRuleShortCircuit(unittest.TestCase):
    def test_benign_allowed_by_rules(self):
        d = moderate("thanks so much", enqueue=False)
        self.assertEqual(d.action, ALLOW_ACTION)
        self.assertEqual(d.layer, "rules")
        self.assertFalse(d.llm_called)

    def test_threat_goes_to_human_via_rules(self):
        d = moderate("I will kill you", enqueue=False)
        self.assertEqual(d.action, HUMAN_ACTION)
        self.assertEqual(d.layer, "rules")
        self.assertTrue(d.needs_human)
        self.assertFalse(d.llm_called)


@needs_model
class TestMLAndLLMPaths(unittest.TestCase):
    def test_confident_safe_allowed_by_ml(self):
        d = moderate("this is a good article about the history of the region", enqueue=False)
        self.assertEqual(d.layer, "ml")
        self.assertEqual(d.action, ALLOW_ACTION)
        self.assertFalse(d.llm_called)

    def test_ambiguous_goes_to_llm(self):
        d = moderate("you are a stupid idiot", enqueue=False)
        self.assertEqual(d.layer, "llm")
        self.assertTrue(d.llm_called)
        self.assertIn(d.action, {HIDE_ACTION, HUMAN_ACTION})

    def test_identity_benign_resolved_by_llm_mock(self):
        d = moderate("gay people deserve equal rights", enqueue=False)
        # Ambiguous to ML -> mock LLM should see it as safe context.
        if d.layer == "llm":
            self.assertEqual(d.action, ALLOW_ACTION)


if __name__ == "__main__":
    unittest.main()
