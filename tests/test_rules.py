"""Unit tests for the Layer 1 rules.

Run:  python -m unittest tests.test_rules -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rules import ALLOW, FLAG, UNRESOLVED, apply_rules


class TestThreats(unittest.TestCase):
    def test_explicit_threat_flagged(self):
        r = apply_rules("I will kill you if you keep editing my page.")
        self.assertEqual(r.action, FLAG)
        self.assertEqual(r.label, "threat")

    def test_go_die_flagged(self):
        r = apply_rules("go die loser")
        self.assertEqual(r.action, FLAG)
        self.assertEqual(r.label, "threat")

    def test_dead_meat_threat_flagged(self):
        r = apply_rules("you are dead meat")
        self.assertEqual(r.action, FLAG)
        self.assertEqual(r.label, "threat")

    def test_gaming_you_are_dead_not_flagged(self):
        # Plain "you are dead" is too common in gaming to auto-flag.
        r = apply_rules("you are dead in the game now")
        self.assertEqual(r.action, UNRESOLVED)

    def test_benign_use_of_kill_not_flagged(self):
        # "kill" without a target must NOT trip the threat rule.
        r = apply_rules("That joke killed me lol")
        self.assertEqual(r.action, UNRESOLVED)


class TestSlurs(unittest.TestCase):
    def test_slur_flagged_identity_attack(self):
        r = apply_rules("you are such a faggot")
        self.assertEqual(r.action, FLAG)
        self.assertEqual(r.label, "identity_attack")

    def test_neutral_identity_word_not_flagged(self):
        # "gay" is a neutral word, not a slur; must fall through to ML.
        r = apply_rules("my gay friend is visiting this weekend")
        self.assertEqual(r.action, UNRESOLVED)

    def test_word_boundary_no_substring_false_positive(self):
        # "spic" must not match "spicy".
        r = apply_rules("this chili is too spicy for me")
        self.assertEqual(r.action, UNRESOLVED)


class TestBenign(unittest.TestCase):
    def test_thanks_allowed(self):
        r = apply_rules("thanks!")
        self.assertEqual(r.action, ALLOW)
        self.assertEqual(r.label, "safe")

    def test_lol_allowed(self):
        self.assertEqual(apply_rules("lol").action, ALLOW)

    def test_short_benign_words_allowed(self):
        self.assertEqual(apply_rules("thanks friend").action, ALLOW)

    def test_empty_allowed(self):
        self.assertEqual(apply_rules("   ").action, ALLOW)


class TestProfanityNotToxic(unittest.TestCase):
    def test_profanity_alone_not_flagged(self):
        # Key design choice: profanity != toxicity.
        r = apply_rules("fuck yeah this game is awesome")
        self.assertEqual(r.action, UNRESOLVED)

    def test_normal_sentence_unresolved(self):
        r = apply_rules("I love this article, very informative.")
        self.assertEqual(r.action, UNRESOLVED)


if __name__ == "__main__":
    unittest.main()
