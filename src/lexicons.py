"""Curated lexicons for the rule-based Layer 1.

These are deliberately SMALL, high-precision seed lists for a teaching demo.
In production you would replace them with a maintained moderation lexicon
(and review them regularly to avoid bias / false positives).

Key design choices:
  * Threat rules need a *target* ("kill you"), not just a keyword ("kill"),
    because "kill" appears in gaming, sports and idioms.
  * Profanity alone is NOT flagged: "fuck yeah, great game" is not toxic.
  * Neutral identity words (gay, muslim, black, ...) are NOT slurs by themselves.
"""

from __future__ import annotations

import re

# --- Threats ---------------------------------------------------------------
# Each pattern is (name, compiled regex). We require a directed target or an
# explicit violent construction to keep precision high.
THREAT_PATTERNS: list[tuple[str, re.Pattern]] = [
    (
        "threaten_violence",
        re.compile(
            r"\b(i('ll| will| am going to|'m gonna| gonna)|we('ll| will| are going to))"
            r"\b[^.!?\n]{0,30}\b(kill|murder|shoot|stab|rape|strangle|bomb)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "direct_violence",
        re.compile(
            r"\b(kill|murder|shoot|stab|rape|strangle)\s+"
            r"(you|u|him|her|them|yours?|your\s+(family|kids|children|wife|husband|mother|father))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "find_and_hurt",
        re.compile(
            r"\b(hunt\s+you\s+down|find\s+(out\s+)?where\s+you\s+live)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "incite_self_harm",
        re.compile(r"\b(go\s+die|kill\s+yourself|kys)\b", re.IGNORECASE),
    ),
    ("death_wish", re.compile(r"\bdeath\s+to\b", re.IGNORECASE)),
    (
        "you_are_dead",
        # Require the idiomatic threat forms; plain "you are dead" is too often
        # gaming/roleplay, so we do not flag it.
        re.compile(r"\byou('re| are)\s+(dead\s+meat|a\s+dead\s+man)\b", re.IGNORECASE),
    ),
]

# --- Slurs / identity attacks ---------------------------------------------
# Minimal seed set. The regex matches whole words, so "ass" does not match
# "class" and "spic" does not match "spicy".
SLUR_TERMS = [
    "nigger",
    "nigga",
    "faggot",
    "fag",
    "retard",
    "kike",
    "spic",
    "chink",
    "wetback",
    "tranny",
    "dyke",
    "coon",
    "raghead",
    "towelhead",
    "beaner",
]
SLUR_RE = re.compile(r"\b(" + "|".join(map(re.escape, SLUR_TERMS)) + r")\b", re.IGNORECASE)

# --- Obvious-benign short replies -----------------------------------------
# Full-phrase match only (after trimming), so we never auto-allow a sentence
# that merely *contains* "nice".
BENIGN_PHRASES = {
    "thanks",
    "thank you",
    "thanks a lot",
    "thank you so much",
    "thx",
    "ty",
    "tyvm",
    "lol",
    "lmao",
    "rofl",
    "nice",
    "nice one",
    "great",
    "great job",
    "awesome",
    "cool",
    "congrats",
    "congratulations",
    "welcome",
    "agreed",
    "agree",
    "+1",
    "well said",
    "good point",
    "hi",
    "hello",
    "hey",
    "ok",
    "okay",
    "yes",
    "no",
    "yeah",
    "yep",
    "nope",
    "sure",
    "haha",
    "hahaha",
    "happy birthday",
    "good luck",
}

# Single benign words used for the "short and only benign words" auto-allow.
# (Any comment whose meaningful words are ALL in this set is allowed.)
BENIGN_WORDS = {
    "thanks",
    "thank",
    "thx",
    "ty",
    "tyvm",
    "lol",
    "lmao",
    "rofl",
    "nice",
    "great",
    "awesome",
    "cool",
    "congrats",
    "congratulations",
    "welcome",
    "agree",
    "agreed",
    "well",
    "said",
    "good",
    "point",
    "hi",
    "hello",
    "hey",
    "ok",
    "okay",
    "yes",
    "no",
    "yeah",
    "yep",
    "nope",
    "sure",
    "haha",
    "hahaha",
    "happy",
    "birthday",
    "luck",
    "friend",
    "mate",
    "buddy",
    "everyone",
}
