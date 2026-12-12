#!/usr/bin/env python3
# -*- coding: utf-8 -*-

r'''###############################################################################
###################################################################################
#
#
#	Lyrics Caps Python Module
#	Version 1.0
#
#	Project Los Angeles
#
#	Tegridy Code 2026
#
#   https://github.com/Tegridy-Code/Project-Los-Angeles
#
#
###################################################################################
###################################################################################
#
#   Copyright 2026 Project Los Angeles / Tegridy Code
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
#
###################################################################################
'''

from __future__ import annotations

###################################################################################
###################################################################################

print('=' * 70)
print('Loading lyricaps Python module...')
print('Please wait...')
print('=' * 70)

__version__ = '2.0.0'

print('lyricaps module version', __version__)
print('=' * 70)

###################################################################################
###################################################################################

"""
lyricaps.py -- Synthetic, natural-sounding lyric description generator.

Fully offline and dependency-light: give it songs as (title, artist, lyrics)
tuples and it returns a readable, precise description of what each lyric is
about, how it feels, who is speaking and how it is built.  No API keys, no
network calls required.

WHAT'S NEW IN 2.0 (output-quality focused rewrite)
    * Evidence quoting -- the strongest 1-2 lines are quoted verbatim inside
      the description, so every text is anchored in the actual words.
    * Coherent paragraph flow -- sentences are ordered (subject -> mood ->
      evidence -> voice -> structure -> effect), share a repetition-tracking
      context so the same adjective never appears twice, and sentence
      openings are varied.
    * Emotional precision -- emotion NOUNS in undercurrent positions (fixes
      v1's "an undercurrent of sorrowful"), bittersweet push-pull detection
      when opposing emotions both run hot, intensifier/diminisher weighting,
      and multi-word emotion phrases ("can't wait", "good times").
    * Mixed-valence moods -- a positive song on a nostalgic theme now reads
      "golden ... warm rather than loud" instead of a generic "uplifting".
    * Title-echo detection ("the title image ... returns like a refrain")
      used only when the title words genuinely repeat in the lyrics.
    * Structure sentences with humanised numbers ("six lines, averaging
      about eleven words each") and verse/chorus layout awareness.
    * Optional VADER sentiment (pip install vaderSentiment) refines the
      overall valence; everything still works without it.
    * Grammar fix: "a euphoric" (not "an euphoric").
    * Extended self-tests: determinism, quote verbatimness, a/an grammar and
      a no-repeated-adjective quality gate.

INSTALL
    pip install tqdm yake                  # required
    pip install vaderSentiment nltk        # optional, improves quality
    python -c "import nltk; [nltk.download(p) for p in ('stopwords','wordnet','omw-1.4')]"
    python lyricaps.py --demo       # run the built-in demo dataset
    python lyricaps.py --selftest   # determinism / consistency checks

PYTHON API
    from lyricaps import LyricDescriber

    d = LyricDescriber(deterministic=True, seed=42, max_workers=8, verbose=1)

    # Single song (a (title, artist, lyrics) tuple):
    desc = d.describe(("Paper Boats", "L. Marlowe", "...lyrics..."))
    print(desc.description)     # the synthetic description
    print(desc.as_dict())       # full structured record (themes, keywords...)

    # Full dataset (list of tuples or dicts), threaded + tqdm progress bar:
    results = d.describe(songs)                 # input order is preserved
    results = d.describe(songs, workers=16)     # override worker count

    # Non-deterministic wording (fresh templates/synonyms on every run):
    d2 = LyricDescriber(deterministic=False)
    desc = d2.describe_one("Title", "Artist", "lyrics text")

WHY IT IS "HYBRID"
    Descriptions are woven from signals actually extracted from the text:
      * themes          - curated lexicon of 16 lyrical topics
      * emotions        - compact NRC-style lexicon + negation handling
      * keywords        - YAKE statistical extraction + tf fallback
      * quotes          - the most evocative lines, chosen by scoring
      * point of view   - pronoun distribution (I / you / we / they)
      * narrative style - confessional / storytelling / anthemic / address
      * structure       - line counts, rhyme density, repetition, sections
    The signals are then fed into hand-written, varied sentence templates,
    so descriptions read naturally while staying anchored to the source.

DETERMINISM
    deterministic=True : each song's RNG is seeded with
        SHA-256(global_seed | title | artist | lyrics)
        so identical inputs give byte-identical descriptions on every run
        and on every machine (Python's process-salted hash() is never used).
        Changing the global seed produces different -- but equally accurate
        -- wording.
    deterministic=False: every call re-seeds from OS entropy, so wording
        varies run to run while the underlying facts stay the same.

NOTES
    * Batch runs use threads.  The pipeline is mostly pure Python CPU work,
      so the GIL limits true parallelism; threads still help around the
      YAKE/NLTK calls, and `max_workers` can be raised freely (or the input
      sharded) for very large corpora.
    * All demo lyrics are original placeholders written for this script.
    * Python 3.9+.  Optional dependencies degrade gracefully.
"""

import argparse
import csv
import hashlib
import json
import logging
import os
import random
import re
import sys
import textwrap
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

__version__ = "2.0.0"

log = logging.getLogger("lyricaps")

# ---------------------------------------------------------------------------
# Optional dependencies -- everything degrades gracefully.
# ---------------------------------------------------------------------------
try:                                    # progress bars
    from tqdm.auto import tqdm as _tqdm
except Exception:                       # pragma: no cover
    _tqdm = None

try:                                    # statistical keyword extraction
    import yake as _yake
except Exception:                       # pragma: no cover
    _yake = None

try:                                    # optional sentiment refinement
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer as _SIA
    _VADER = _SIA()

    def _vader_compound(text: str) -> float:
        return _VADER.polarity_scores(text)["compound"]
except Exception:                       # pragma: no cover
    _VADER = None

    def _vader_compound(text: str) -> float:
        return 0.0

_NLTK_STATE = {"tried": False, "ok": False, "lemmatizer": None}
_NLP_LOCK = threading.Lock()   # NLTK lazy-loading is not thread-safe on first use


def _try_init_nltk() -> bool:
    """Lazily initialise NLTK (wordnet lemmatizer).  Safe if offline.

    The lemmatizer is warmed up in the calling thread: NLTK's lazy corpus
    loader races when several threads touch it for the first time.
    """
    if _NLTK_STATE["tried"]:
        return _NLTK_STATE["ok"]
    with _NLP_LOCK:
        if _NLTK_STATE["tried"]:
            return _NLTK_STATE["ok"]
        _NLTK_STATE["tried"] = True
        try:
            import nltk
            for resource, path in (("stopwords", "corpora/stopwords"),
                                   ("wordnet", "corpora/wordnet"),
                                   ("omw-1.4", "corpora/omw-1.4")):
                try:
                    nltk.data.find(path)
                except LookupError:
                    nltk.download(resource, quiet=True)
            from nltk.stem import WordNetLemmatizer
            lemmatizer = WordNetLemmatizer()
            # Warm up every POS branch so later thread access never lazily loads.
            for word in ("memory", "memories", "running", "runs", "candles", "better"):
                lemmatizer.lemmatize(word)
            _NLTK_STATE["lemmatizer"] = lemmatizer
            _NLTK_STATE["ok"] = True
        except Exception as exc:            # pragma: no cover
            log.debug("NLTK unavailable (%s); using built-in fallbacks.", exc)
            _NLTK_STATE["ok"] = False
        return _NLTK_STATE["ok"]


# ---------------------------------------------------------------------------
# Built-in stopword fallback (used only if NLTK stopwords are unavailable)
# ---------------------------------------------------------------------------
_FALLBACK_STOPWORDS = frozenset("""
a about above after again all am an and any are aren't as at be because been
before being below between both but by can can't cannot could couldn't did
didn't do does doesn't doing don't down during each few for from further had
hadn't has hasn't have haven't having he he'd he'll he's her here hers herself
him himself his how i i'd i'll i'm i've if in into is isn't it it's its itself
let's me more most mustn't my myself no nor not of off on once only or other
ought our ours ourselves out over own same shan't she she'd she'll she's
should shouldn't so some such than that the their theirs them themselves then
there these they they'd they'll they're they've this those through to too
under until up very was wasn't we we'd we'll we're we've were weren't what
when where which while who whom why with won't would wouldn't you you'd you'll
you're you've your yours yourself yourselves just oh yeah ooh oh-oh hey na la
o uh um mm mmm ain't gonna wanna gotta 'cause cause im ive youre dont cant
wont ya got get gotta
""".split())


def _get_stopwords() -> frozenset:
    """NLTK stopwords if available, otherwise the built-in list."""
    if _try_init_nltk():
        try:
            from nltk.corpus import stopwords as _sw
            return frozenset(_sw.words("english")) | _FALLBACK_STOPWORDS
        except Exception:               # pragma: no cover
            pass
    return _FALLBACK_STOPWORDS


STOPWORDS: frozenset = _get_stopwords()

# ---------------------------------------------------------------------------
# Theme lexicon: 16 lyrical topics.  Each theme carries natural noun phrases
# ("nps") and verb phrases ("verbs") used to build sentences, plus keyword
# phrases matched against the (normalized) lyric text.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Theme:
    label: str
    nps: Tuple[str, ...]
    verbs: Tuple[str, ...]
    keywords: Tuple[str, ...]


THEMES: Dict[str, Theme] = {
    "romantic_love": Theme(
        "romantic love",
        ("two people falling for each other", "a love sung straight to the heart",
         "the giddy early days of being in love"),
        ("celebrating", "singing about", "leaning into"),
        ("love", "heart", "baby", "kiss", "kissing", "yours", "forever", "together",
         "falling", "fall", "in love", "hold you", "hold me", "need you", "want you",
         "beautiful", "smile", "stay", "closer", "lips", "touch", "angel", "darling",
         "heartbeat", "marry"),
    ),
    "heartbreak": Theme(
        "heartbreak",
        ("the wreckage of a relationship that has ended", "love that has fallen apart",
         "the quiet devastation of a breakup"),
        ("processing", "wrestling with", "picking through the pieces of"),
        ("goodbye", "broken", "apart", "over you", "used to", "let go", "letting go",
         "cried", "crying", "tears", "hurt", "hurts", "left me", "you left",
         "moving on", "last time", "end of us", "empty", "done wrong", "forget you",
         "walked away", "walk away", "ashes", "lies", "lied", "burn", "burned"),
    ),
    "longing_distance": Theme(
        "longing and distance",
        ("the ache of loving someone far away or out of reach",
         "distance and the longing that comes with it",
         "loving someone from the wrong side of the map"),
        ("aching over", "reaching across the distance of", "counting the days in"),
        ("miss you", "missing you", "far away", "miles", "distance", "ocean",
         "wish you", "wish i", "waiting", "wait for", "come back", "come home",
         "somewhere", "phone", "photograph", "long distance", "thousand miles",
         "without you", "reach you", "letter", "letters"),
    ),
    "betrayal_anger": Theme(
        "betrayal and anger",
        ("anger at someone who broke their trust", "being wronged and refusing to swallow it",
         "a trust that was broken and the fury left behind"),
        ("calling out", "venting", "settling the score over"),
        ("liar", "lied", "cheat", "cheated", "betray", "betrayal", "fake", "snake",
         "hate", "hate you", "mad", "angry", "used me", "two-faced", "how could you",
         "never again", "payback", "karma", "revenge", "done me wrong", "blame",
         "broken trust"),
    ),
    "party_celebration": Theme(
        "celebration and nightlife",
        ("a night of dancing, celebration and living in the moment",
         "one loud, glittering night out", "the kind of night people brag about later"),
        ("celebrating", "hyping up", "raising a glass to"),
        ("party", "dance", "dancing", "dancin", "tonight", "club", "drink", "drinking",
         "champagne", "shots", "bottle", "lights", "dj", "beat", "bass", "turn it up",
         "raise your glass", "celebrate", "weekend", "friday", "night out", "hands up",
         "fireworks", "alive", "wild", "move your body"),
    ),
    "nostalgia_memories": Theme(
        "nostalgia and memory",
        ("memory, childhood and the people left in the past",
         "looking back at a time that is gone", "the country of the way things used to be"),
        ("looking back on", "sifting through memories of", "revisiting"),
        ("remember", "remember when", "memory", "memories", "back then", "those days",
         "old days", "summer", "young", "younger", "seventeen", "sixteen",
         "high school", "hometown", "old house", "photograph", "photo", "used to be",
         "way back", "when we were", "growing up", "throwback"),
    ),
    "loneliness_isolation": Theme(
        "loneliness and isolation",
        ("loneliness and the empty space where someone used to be",
         "being alone in a crowded world", "the silence left behind when everyone goes home"),
        ("sitting with", "dwelling on", "circling the edges of"),
        ("lonely", "loneliness", "alone", "empty", "nobody", "no one", "hollow",
         "ghost", "invisible", "by myself", "on my own", "cold", "nothing left",
         "void", "silence", "echo", "walls", "dark room", "forgotten"),
    ),
    "self_empowerment": Theme(
        "self-empowerment",
        ("self-worth, confidence and standing back up",
         "learning to believe in yourself again", "picking yourself up off the floor"),
        ("affirming", "pumping up", "insisting on"),
        ("stronger", "strong", "believe", "believe in", "myself", "i can", "i will",
         "unstoppable", "fire", "flame", "rise", "rise up", "stand up", "stand tall",
         "survivor", "warrior", "queen", "king", "crown", "worthy", "enough",
         "thunder", "champion", "never give up", "better than"),
    ),
    "faith_spirituality": Theme(
        "faith and spirituality",
        ("faith, prayer and something bigger than oneself",
         "reckoning with God and grace", "a conversation with heaven"),
        ("praying through", "wrestling with heaven over", "testifying about"),
        ("god", "lord", "jesus", "pray", "praying", "prayer", "heaven", "angel",
         "angels", "soul", "spirit", "holy", "grace", "mercy", "sin", "saved",
         "salvation", "church", "cross", "amen", "hallelujah", "blessed", "miracle",
         "faith", "bless", "blessing", "kingdom", "pilgrim", "testify", "psalm",
         "gospel", "altar"),
    ),
    "rebellion_freedom": Theme(
        "rebellion and freedom",
        ("breaking the rules and claiming freedom",
         "refusing to be told what to be", "running from the fence to the open road"),
        ("declaring", "shouting down", "breaking loose from"),
        ("freedom", "free", "rules", "break the rules", "rebel", "fight", "no control",
         "run away", "escape", "wild", "reckless", "chains", "break free", "live fast",
         "my way", "no one can tell me", "system", "wires", "windows down"),
    ),
    "loss_grief": Theme(
        "loss and grief",
        ("grieving someone who is gone", "loss and the space a person leaves behind",
         "learning to live around an absence"),
        ("mourning", "holding a candle for", "sitting beside"),
        ("died", "death", "gone too soon", "passed away", "funeral", "grave",
         "miss him", "miss her", "legacy", "candle", "flowers", "tombstone",
         "rest in peace", "empty chair", "said goodbye", "forever young", "ashes",
         "widow"),
    ),
    "desire_attraction": Theme(
        "desire and attraction",
        ("physical attraction and the tension of a first spark",
         "wanting someone and saying so", "gravity between two people in a room"),
        ("flirting with", "leaning into", "turning up the heat on"),
        ("body", "slow", "close", "closer", "skin", "lips", "kiss", "taste", "whisper",
         "breath", "heat", "hot", "sugar", "honey", "dangerous", "trouble", "bad boy",
         "bad girl", "one night", "look at you", "dress", "perfume", "want your",
         "drive me"),
    ),
    "dreams_aspiration": Theme(
        "dreams and aspiration",
        ("chasing dreams and a better life", "ambition, hunger and the long climb",
         "a someday that keeps the narrator up at night"),
        ("chasing", "reaching for", "betting on"),
        ("dream", "dreams", "someday", "one day", "make it", "gonna make", "top",
         "sky", "stars", "fly", "flying", "higher", "city lights", "skyline",
         "hustle", "grind", "work hard", "better life", "out of here",
         "leave this town", "future", "fortune", "fame"),
    ),
    "time_passing": Theme(
        "time and its passing",
        ("time slipping away and the urge to hold on",
         "clocks, seasons and everything that fades", "the strange speed at which years go by"),
        ("racing against", "marking", "measuring out"),
        ("time", "years", "older", "seasons", "winter", "autumn", "clock", "midnight",
         "tomorrow", "yesterday", "too late", "running out", "moments", "fade",
         "fading", "another year", "turn back", "hands of time", "before it's gone",
         "days like"),
    ),
    "home_journey": Theme(
        "home and the journey",
        ("home, roads and the journey between", "leaving, returning and everything in between",
         "the miles between where you are and where you're from"),
        ("traveling through", "mapping out", "heading back toward"),
        ("home", "hometown", "road", "roads", "highway", "drive", "driving", "train",
         "bus", "leaving", "leaving town", "coming home", "country", "small town",
         "map", "wheels", "miles from", "gasoline", "motel", "horizon", "wander",
         "headlights", "dust"),
    ),
    "reflection_life": Theme(
        "reflection on life",
        ("the big questions about life and what it all means",
         "standing back and taking stock of a life", "wondering aloud at the whole enterprise"),
        ("musing on", "asking questions about", "taking stock of"),
        ("life", "why", "meaning", "who am i", "what if", "wonder", "question",
         "questions", "lesson", "truth", "real", "world", "human", "alive", "exist",
         "purpose", "answer", "answers", "maybe", "deeper", "everything", "nothing"),
    ),
}

# ---------------------------------------------------------------------------
# Emotion lexicon (compact, NRC-inspired).  WORD2EMO indexes single words,
# PHRASE2EMO indexes multi-word entries ("can't wait") which are matched
# against the joined normalized text.  Negation dampens/flip simple reads;
# intensifiers and diminishers re-weight the hit.
# ---------------------------------------------------------------------------
EMOTIONS: Dict[str, Tuple[str, ...]] = {
    "joy": ("happy", "happiness", "joy", "smile", "smiling", "laugh", "laughing",
            "dancing", "sunshine", "bright", "alive", "amazing", "wonderful",
            "celebrate", "celebrating", "fun", "good times", "feel good", "high",
            "flying", "free", "blessed", "glad", "delight", "magic", "shine",
            "shining", "gold", "jump", "awesome", "perfect", "great", "light"),
    "love": ("love", "loved", "loving", "heart", "baby", "darling", "honey",
             "sweet", "kiss", "kissing", "holding", "hold", "care", "forever",
             "yours", "mine", "need you", "want you", "angel", "beautiful",
             "belong", "tender", "gentle", "warm", "safe", "marry", "soulmate",
             "heartbeat", "adore", "cherish", "dear"),
    "sadness": ("sad", "cry", "crying", "tears", "weep", "lonely", "alone",
                "heartbreak", "heartbroken", "broken", "empty", "hollow", "gone",
                "lost", "lose", "losing", "miss", "missing", "blue", "rain",
                "raining", "cold", "goodbye", "sorrow", "hurt", "hurting", "pain",
                "sorry", "regret", "despair", "misery", "faded", "dying",
                "over now", "can't go on", "nothing without", "cried"),
    "anger": ("angry", "anger", "mad", "hate", "hating", "hate you", "fight",
              "fighting", "scream", "screaming", "shout", "yelling", "burn",
              "burning", "rage", "furious", "pissed", "damn", "hell", "war",
              "blood", "destroy", "destroyed", "revenge", "payback", "liar",
              "cheat", "betray", "fed up", "explode", "break", "broke"),
    "fear": ("afraid", "scared", "fear", "terrified", "panic", "anxious",
             "anxiety", "nervous", "worry", "worried", "shadow", "shadows",
             "dark", "darkness", "nightmare", "nightmares", "hide", "hiding",
             "danger", "dangerous", "trembling", "shake", "shaking", "drown",
             "drowning", "sinking", "fall apart", "lost control", "haunted"),
    "trust": ("trust", "believe", "believe in", "faithful", "honest", "true",
              "truth", "promise", "promises", "swear", "count on", "rely",
              "loyal", "friend", "friends", "family", "together", "home", "safe",
              "shelter", "anchor", "hold on", "hold my hand", "stay", "by my side",
              "got my back", "steady", "rock"),
    "anticipation": ("waiting", "wait", "can't wait", "soon", "tomorrow",
                     "coming", "gonna", "about to", "ready", "almost", "nearly",
                     "countdown", "tonight", "finally", "someday", "one day",
                     "looking forward", "chase", "chasing", "running to", "hurry",
                     "breathless", "any day", "any minute"),
    "surprise": ("suddenly", "surprise", "unexpected", "whoa", "wow",
                 "didn't expect", "never thought", "out of nowhere", "twist",
                 "shock", "shocked", "speechless", "can't believe", "unbelievable",
                 "strange", "changed", "everything changed", "what now"),
    "disgust": ("disgusting", "gross", "sick", "sick of", "tired of", "filthy",
                "rotten", "poison", "bitter", "venom", "ugly", "trash", "garbage",
                "waste", "fake", "phony", "creep", "done with", "enough",
                "never again", "lies", "liar"),
}

WORD2EMO: Dict[str, str] = {}
PHRASE2EMO: Dict[str, str] = {}
for _emo, _words in EMOTIONS.items():
    for _w in _words:
        if " " in _w:
            PHRASE2EMO.setdefault(_w, _emo)
        else:
            WORD2EMO.setdefault(_w, _emo)

NEGATORS = frozenset(("not", "no", "never", "none", "nobody", "nothing",
                      "don't", "can't", "won't", "didn't", "isn't", "wasn't",
                      "couldn't", "wouldn't", "shouldn't", "ain't"))
NEG_FLIP = {"joy": "sadness", "sadness": "joy", "love": "sadness",
            "trust": "anger", "anticipation": "fear"}
INTENSIFIERS = frozenset(("so", "very", "really", "too", "deeply", "truly",
                         "always", "forever", "utterly", "completely", "downright"))
DIMINISHERS = frozenset(("maybe", "perhaps", "kinda", "sorta", "slightly",
                         "almost", "half", "barely", "hardly"))

# Noun forms for emotions (used in "an undercurrent of ..." positions) and
# polarity helpers for valence blending.
EMOTION_NOUNS: Dict[str, str] = {"joy": "joy", "love": "tenderness",
                                 "sadness": "sadness", "anger": "anger",
                                 "fear": "fear", "trust": "trust",
                                 "anticipation": "anticipation",
                                 "surprise": "surprise", "disgust": "disgust"}
POSITIVE_EMOTIONS = frozenset(("joy", "love", "trust", "anticipation", "surprise"))
NEGATIVE_EMOTIONS = frozenset(("sadness", "anger", "fear", "disgust"))
OPPOSING_EMOTION_PAIRS: Tuple[frozenset, ...] = (
    frozenset(("joy", "sadness")),
    frozenset(("love", "sadness")),
    frozenset(("joy", "fear")),
    frozenset(("joy", "anger")),
    frozenset(("anticipation", "fear")),
    frozenset(("trust", "anger")),
)

# ---------------------------------------------------------------------------
# Style pools used by the sentence builders.
# ---------------------------------------------------------------------------
MOOD: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "joy": {"adjs": ("uplifting", "sun-soaked", "euphoric", "bright-eyed", "buoyant"),
            "detail": "all momentum and open windows"},
    "love": {"adjs": ("tender", "warm", "smitten", "unhurried", "soft-spoken"),
             "detail": "warm and close to the ear"},
    "sadness": {"adjs": ("melancholy", "wistful", "sorrowful", "rain-stained"),
                "detail": "quiet and heavy, more aftermath than event"},
    "anger": {"adjs": ("seething", "furious", "pointed", "raw", "razor-edged"),
              "detail": "pointed and unapologetic"},
    "fear": {"adjs": ("anxious", "restless", "tense", "shadowed", "white-knuckled"),
             "detail": "bracing for the worst"},
    "trust": {"adjs": ("sincere", "steadfast", "reassuring", "grounded"),
              "detail": "sincere, almost conversational"},
    "anticipation": {"adjs": ("breathless", "coiled", "restless", "leaning-forward"),
                     "detail": "leaning hard into what comes next"},
    "surprise": {"adjs": ("startling", "wide-eyed", "topsy-turvy", "whiplash-quick"),
                 "detail": "full of sudden turns"},
    "disgust": {"adjs": ("bitter", "disillusioned", "acerbic", "sour"),
                "detail": "bitter without apology"},
}

STYLE_ADJS: Dict[str, Tuple[str, ...]] = {
    "joy": ("sun-soaked", "high-voltage", "grinning", "sky-high"),
    "love": ("heart-on-sleeve", "gentle", "starry-eyed"),
    "sadness": ("rain-washed", "quietly devastating", "dusk-lit"),
    "anger": ("sharp-elbowed", "unapologetic", "searing"),
    "fear": ("white-knuckled", "shadowed", "braced"),
    "trust": ("steady-handed", "grounded", "open-hearted"),
    "anticipation": ("coiled", "forward-leaning", "spark-wired"),
    "surprise": ("left-turning", "startled", "plot-twisting"),
    "disgust": ("acid-edged", "bitter-tongued", "disillusioned"),
}
FALLBACK_STYLE: Tuple[str, ...] = ("striking", "evocative", "vivid",
                                   "atmospheric", "closely observed")

# Fallback pools driven by the *theme's* valence when the emotion lexicon has
# no strong signal -- keeps mood/style accurate even on emotionally sparse
# text.  "pos_quiet" is a warm positive over a neutral/nostalgic theme;
# "neg_wistful" is a negative undercurrent under a happy theme (and vice
# versa) -- the bittersweet registers.
VALENCE_MOOD: Dict[str, Dict[str, Any]] = {
    "pos": {"adjs": ("uplifting", "high-energy", "bright"),
            "detail": "made for movement and volume"},
    "pos_quiet": {"adjs": ("golden", "unhurried", "fond"),
                  "detail": "warm rather than loud"},
    "neg": {"adjs": ("heavy-hearted", "bittersweet", "low-lit"),
            "detail": "an ache carried through the whole song"},
    "neg_wistful": {"adjs": ("wistful", "clouded", "misty-eyed"),
                    "detail": "a happy surface with something heavier underneath"},
    "neutral": {"adjs": ("reflective", "bittersweet", "quiet"),
                "detail": "looking back more than living in the moment"},
}
VALENCE_STYLE: Dict[str, Tuple[str, ...]] = {
    "pos": ("sun-soaked", "high-voltage", "soaring"),
    "pos_quiet": ("golden", "soft-lit", "fond"),
    "neg": ("rain-washed", "heavy-hearted", "quietly devastating"),
    "neg_wistful": ("bittersweet", "wistful", "half-smiling"),
    "neutral": ("bittersweet", "reflective", "closely observed"),
}

EFFECT_POOLS: Dict[str, Tuple[str, ...]] = {
    "pos": ("a warm hand on the shoulder", "pure forward momentum",
            "a sing-along waiting to happen", "sunlight caught in amber"),
    "pos_quiet": ("sunlight caught in amber", "a memory you can walk around in",
                  "a keepsake rather than a statement"),
    "neg": ("a wound examined rather than bandaged", "catharsis more than comfort",
            "a raw nerve handled with care", "a closed door heard from the other side"),
    "neg_wistful": ("a grin with something behind the eyes", "confetti with an undertow",
                    "a toast that tastes like goodbye"),
    "neutral": ("a photograph that keeps developing", "time folded in on itself",
                "a long look out of a window"),
}
THEME_VALENCE: Dict[str, str] = {
    "romantic_love": "pos", "party_celebration": "pos", "self_empowerment": "pos",
    "faith_spirituality": "pos", "rebellion_freedom": "pos",
    "dreams_aspiration": "pos", "desire_attraction": "pos",
    "heartbreak": "neg", "betrayal_anger": "neg", "loneliness_isolation": "neg",
    "loss_grief": "neg", "longing_distance": "neg",
    "nostalgia_memories": "neutral", "time_passing": "neutral",
    "home_journey": "neutral", "reflection_life": "neutral",
}
GENERIC_NPS: Tuple[str, ...] = (
    "something personal the writer needed to say out loud",
    "a feeling the words keep circling without naming",
    "an emotional weather report more than a story",
)

# Sentence-level verbs for the opener ("In 'X', <artist> unpacks ...").
SENTENCE_VERBS: Tuple[str, ...] = ("sings about", "sits with", "maps out",
                                   "unpacks", "traces", "circles back to",
                                   "dwells on", "lays out")

# ---------------------------------------------------------------------------
# Point of view / narrative style / structure pools
# ---------------------------------------------------------------------------
# Words that carry theme/emotion signal in some songs but are simply too
# common across all lyrics to trust at full weight (e.g. 'tonight' fires the
# party theme in heartbreak songs).  They still count, just discounted.
GENERIC_WORDS = frozenset(("tonight", "alive", "light", "lights", "free", "wild",
                           "time", "years", "life", "world", "everything",
                           "nothing", "why", "maybe", "truth", "real", "human",
                           "question", "questions", "answer", "answers",
                           "lesson", "wonder", "fade", "fading", "moment",
                           "moments", "soon", "coming", "gonna", "finally",
                           "high", "almost"))
WEAK_SINGLE_WORDS = frozenset(("told", "said", "went", "came", "took", "gave",
                               "made", "put", "let", "get", "got", "way",
                               "day", "days", "thing", "things", "man",
                               "girl", "boy", "move", "hear", "know", "back"))

# Common concrete/imagery nouns: boost lines that contain them when picking
# the 1-2 lines to quote inside a description.
CONCRETE_NOUNS = frozenset("""
river water waters boat boats letter letters light lights door doors doorway
window windows road roads heart hands hand eyes eye fire flame rain snow wind
moon sun star stars street streets morning coffee kitchen table chair phone
photograph photographs photo train car cars wheel wheels home house porch
ocean sea shore tide candle candles glass bottle streetlight streetlights
skyline city town field fields tree trees leaf leaves flower flowers bird
birds wing wings cloud clouds bridge gate garden fence yard mailbox envelope
stamp stamps mirror clock bed dream dreams bone blood skin shoulder shoulders
knee knees tear tears smile lips mouth voice whisper echo silence shadow
shadows ghost ghosts name names number numbers storm thunder lightning wave
waves sand salt sugar honey tea wine bread whiskey champagne cigarette guitar
piano radio microphone scar ash ashes dust smoke floor wall ceiling hallway
summer winter autumn spring dawn dusk midnight sunrise sunset horizon
""".split())

_PRONOUNS: Dict[str, Tuple[str, ...]] = {
    "first_person": ("i", "i'm", "i've", "i'll", "i'd", "me", "my", "myself", "mine"),
    "second_person": ("you", "you're", "you've", "you'll", "you'd", "your",
                      "yours", "yourself"),
    "first_plural": ("we", "we're", "we've", "we'll", "we'd", "us", "our", "ours"),
    "third_person": ("he", "she", "him", "her", "his", "hers", "they", "them",
                     "their", "theirs"),
}
_PRON_LOOKUP: Dict[str, str] = {p: g for g, ps in _PRONOUNS.items() for p in ps}

POV_PHRASES: Dict[str, str] = {
    "first_person": "speaks in the first person, keeping everything close to home",
    "second_person": "addresses a 'you' head-on, like a letter set to music",
    "first_plural": "speaks as a collective 'we', turning private feeling into something shared",
    "third_person": "keeps a little distance, letting the story unfold in the third person",
    "mixed": "moves between 'I' and 'you', a conversation more than a monologue",
}

NARRATIVE_TAILS: Dict[str, str] = {
    "confessional": "with the confessional immediacy of a diary entry",
    "storytelling": "in the manner of a short story told over chords",
    "direct_address": "with the intimacy of a conversation",
    "anthemic": "with the wide-open energy of an anthem",
    "reflective": "in a reflective, looking-out-the-window register",
}

IMPERATIVES = frozenset(("come", "take", "hold", "stand", "rise", "raise", "put",
                         "give", "say", "tell", "look", "listen", "jump", "move",
                         "turn", "keep", "believe", "remember", "close", "light",
                         "lift", "throw", "dance", "run", "wait", "stop", "don't",
                         "let's", "leave", "call", "bring", "show"))

SECTION_RE = re.compile(
    r"^\s*[\[\(\{]?\s*(intro|verse|pre-chorus|pre\s*chorus|chorus|post-chorus|"
    r"bridge|hook|refrain|interlude|outro|coda|breakdown|drop|solo)"
    r"(\s*[:\-0-9].*)?[\]\)\}]?\s*$", re.IGNORECASE)

# Opener templates: (needs_artist, needs_theme, template).  Templates that
# "need a theme" are only used when theme detection is confident, so generic
# noun phrases never get forced into constructions built for real themes.
OPENER_TEMPLATES: Tuple[Tuple[bool, bool, str], ...] = (
    (False, False, '"{t}"{by} is {aan} {style} {form} about {np}.'),
    (False, True, '"{t}"{by} turns {np} into {aan} {style} {form}.'),
    (True, True, 'In "{t}", {artist} {verb} {np}, shaping it into {aan} {style} {form}.'),
    (True, True, 'With "{t}", {artist} delivers {aan} {style} {form} built around {np}.'),
    (False, True, '"{t}"{by} centers on {np}, and the {style} {form} that results leans all the way in.'),
    (True, False, 'In "{t}", {artist} goes all in on {np}, and the commitment shows.'),
)

NEUTRAL_MOOD_TEMPLATES: Tuple[str, ...] = (
    "The tone is kept deliberately restrained — more implied than stated.",
    "Emotionally it is hard to pin down: the lyrics let imagery do most of the talking.",
    "The writing keeps its feelings close to the vest, trusting detail over declaration.",
)

FALLBACK_TAILS: Tuple[str, ...] = (
    "Beyond that, it keeps a few cards close to its chest.",
    "There is more going on between the lines than the lines admit.",
)

# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------
@dataclass
class Signals:
    """Everything extracted from one lyric; feeds the description builders."""
    themes: List[Tuple[str, float]] = field(default_factory=list)
    emotions: List[Tuple[str, float]] = field(default_factory=list)
    keywords: List[str] = field(default_factory=list)
    quotes: List[str] = field(default_factory=list)
    pov: str = "mixed"
    narrative_style: str = "reflective"
    valence: str = "neutral"
    vader_compound: Optional[float] = None
    structure: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Description:
    """One finished description plus all supporting signals."""
    title: str
    artist: str
    description: str
    mode: str
    seed: Optional[int]
    signals: Signals
    duration_ms: float
    warnings: List[str] = field(default_factory=list)
    error: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "title": self.title,
            "artist": self.artist,
            "description": self.description,
            "mode": self.mode,
            "seed": self.seed,
            "duration_ms": round(self.duration_ms, 2),
            "warnings": list(self.warnings),
            "error": self.error,
            "signals": {
                "themes": [[n, round(s, 4)] for n, s in self.signals.themes],
                "emotions": [[n, round(s, 4)] for n, s in self.signals.emotions],
                "keywords": list(self.signals.keywords),
                "quotes": list(self.signals.quotes),
                "pov": self.signals.pov,
                "narrative_style": self.signals.narrative_style,
                "valence": self.signals.valence,
                "vader_compound": self.signals.vader_compound,
                "structure": self.signals.structure,
            },
        }

    def __str__(self) -> str:
        if self.error:
            return f"[error] {self.artist} - {self.title}: {self.error}"
        return f"{self.artist} - {self.title}\n{self.description}"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _a_an(phrase: str) -> str:
    """'an' before vowel *sounds* -- note 'a euphoric' (/'ju:/), not 'an'."""
    if not phrase:
        return "a"
    head = phrase.strip().lower()
    if head[:2] == "eu":          # euphoric, Europe -> consonant sound
        return "a"
    return "an" if head[0] in "aeiou" else "a"


def _join_natural(items: Sequence[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f" and {items[-1]}"


_NUM_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six",
              7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven",
              12: "twelve", 13: "thirteen", 14: "fourteen", 15: "fifteen",
              16: "sixteen", 17: "seventeen", 18: "eighteen", 19: "nineteen",
              20: "twenty"}


def _humanize_int(n: int) -> str:
    """12 -> 'twelve' for small counts; digits beyond twenty."""
    return _NUM_WORDS.get(n, str(n))


def _polish(text: str) -> str:
    """Tidy whitespace/punctuation artifacts before returning a description."""
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    return text


# ---------------------------------------------------------------------------
# The main engine
# ---------------------------------------------------------------------------
class LyricDescriber:
    """Synthetic lyric description generator (offline, hybrid NLP).

    Parameters
    ----------
    deterministic : bool
        True (default) -> stable, reproducible descriptions (SHA-256 seeded).
        False          -> fresh wording from OS entropy on every call.
    seed : int
        Global seed used only in deterministic mode.
    target_sentences : int
        Approximate length of each description (clamped to 2..6).
    max_workers : int, optional
        Thread count for batch runs (default: cpu_count + 4, capped at 8).
    verbose : int
        0 = quiet (progress bar only), 1 = per-song summaries, 2 = full
        stage-by-stage debug logs.
    show_progress : bool
        Toggle the tqdm progress bar for batch runs.
    use_yake : bool
        Use YAKE for statistical keyword extraction when available.
    use_quotes : bool
        Quote the strongest 1-2 lyric lines inside each description.
    """

    def __init__(self,
                 deterministic: bool = True,
                 seed: int = 42,
                 target_sentences: int = 4,
                 max_workers: Optional[int] = None,
                 verbose: int = 0,
                 show_progress: bool = True,
                 use_yake: bool = True,
                 use_quotes: bool = True) -> None:
        self.deterministic = bool(deterministic)
        self.seed = int(seed)
        self.target_sentences = max(2, min(6, int(target_sentences)))
        self.max_workers = max_workers
        self.verbose = int(verbose)
        self.show_progress = bool(show_progress)
        self.use_yake = bool(use_yake)
        self.use_quotes = bool(use_quotes)
        self._setup_logging()
        _try_init_nltk()

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def describe(self, songs: Union[Sequence[Any], Tuple[str, str, str], Dict[str, str]],
                 *, workers: Optional[int] = None,
                 single: Optional[bool] = None) -> Union[Description, List[Description]]:
        """Describe one song or a whole dataset.

        Auto-detects the input shape:
          * a 3-tuple/list of strings          -> single song -> one Description
          * a dict {"title","artist","lyrics"} -> single song -> one Description
          * an iterable of the above           -> dataset  -> list of Descriptions
                                                   (threaded, tqdm progress bar)
        ``single=True/False`` overrides detection.  Input order is preserved;
        per-song failures become Description records with ``error`` set.
        """
        if isinstance(songs, str):
            raise TypeError("Pass a (title, artist, lyrics) tuple, a list of "
                            "such tuples, or dicts -- not a bare string.")
        is_single = single if single is not None else self._looks_single(songs)
        if is_single:
            title, artist, lyrics = self._normalize_song(songs)
            return self._describe_normalized(title, artist, lyrics)
        return self.describe_many(list(songs), workers=workers)

    def describe_one(self, song: Any, artist: Any = None, lyrics: Any = None) -> Description:
        """Describe exactly one song.

        Accepts either ``describe_one((t, a, l))``, ``describe_one({"title": ...})``
        or ``describe_one(t, a, l)``.
        """
        if artist is None and lyrics is None:
            title, artist, lyrics = self._normalize_song(song)
        elif isinstance(song, str):
            title = song
        else:
            raise TypeError("describe_one expects (song) or (title, artist, lyrics).")
        return self._describe_normalized(str(title).strip(),
                                         "" if artist is None else str(artist).strip(),
                                         "" if lyrics is None else str(lyrics).strip())

    def describe_many(self, songs: Iterable[Any], workers: Optional[int] = None) -> List[Description]:
        """Describe a dataset with a thread pool + tqdm progress bar."""
        songs = list(songs)
        results: List[Optional[Description]] = [None] * len(songs)
        jobs: List[Tuple[int, str, str, str]] = []
        for i, song in enumerate(songs):
            try:
                t, a, l = self._normalize_song(song)
                jobs.append((i, t, a, l))
            except Exception as exc:
                results[i] = self._error_result(song, exc)

        workers = workers or self.max_workers or min(8, (os.cpu_count() or 4) + 4)
        if jobs:
            with ThreadPoolExecutor(max_workers=min(workers, len(jobs)),
                                    thread_name_prefix="lyr") as pool:
                futures = {pool.submit(self._describe_normalized, t, a, l): idx
                           for idx, t, a, l in jobs}
                bar = None
                if self.show_progress and _tqdm is not None:
                    bar = _tqdm(total=len(futures), desc="Describing lyrics",
                                unit="song")
                for fut in as_completed(futures):
                    idx = futures[fut]
                    try:
                        results[idx] = fut.result()
                    except Exception as exc:            # defensive: never kill batch
                        log.error("Song #%d raised: %s", idx, exc)
                        results[idx] = self._error_result(songs[idx], exc)
                    if bar is not None:
                        bar.update(1)
                if bar is not None:
                    bar.close()

        # Fill any leftover slots (shouldn't happen, but never return None).
        for i, r in enumerate(results):
            if r is None:
                results[i] = self._error_result(songs[i], RuntimeError("no result"))
        return list(results)

    # ------------------------------------------------------------------ #
    # Core per-song pipeline
    # ------------------------------------------------------------------ #
    def _describe_normalized(self, title: str, artist: str, lyrics: str) -> Description:
        t0 = time.perf_counter()
        warnings: List[str] = []
        rng = self._song_rng(title, artist, lyrics)
        log.debug("[%s] pipeline start (mode=%s)", title,
                  "deterministic" if self.deterministic else "non-deterministic")

        signals, warns = self._extract_signals(title, lyrics)
        warnings.extend(warns)
        description = self._compose(title, artist, signals, rng)
        duration_ms = (time.perf_counter() - t0) * 1000.0

        result = Description(
            title=title,
            artist=artist or "(unknown artist)",
            description=description,
            mode="deterministic" if self.deterministic else "non-deterministic",
            seed=self.seed if self.deterministic else None,
            signals=signals,
            duration_ms=duration_ms,
            warnings=warnings,
        )
        log.info("[%s - %s] themes=%s emotions=%s valence=%s | %d chars in %.1f ms",
                 result.artist, result.title,
                 [t[0] for t in signals.themes[:2]] or "n/a",
                 [e[0] for e in signals.emotions[:2]] or "n/a",
                 signals.valence, len(description), duration_ms)
        return result

    def _extract_signals(self, title: str, lyrics: str) -> Tuple[Signals, List[str]]:
        sig = Signals()
        warnings: List[str] = []

        # --- preprocessing -------------------------------------------------
        try:
            t0 = time.perf_counter()
            lyric_lines, sections, line_sections = self._split_sections(lyrics)
            text = "\n".join(lyric_lines)
            norm = self._normalize(text)
            tokens = norm.split()
            token_counter = Counter(tokens)
            content_tokens = [t for t in tokens
                              if t not in STOPWORDS and len(t) > 2
                              and any(c.isalpha() for c in t)]
            log.debug("[%s] preprocess: %d lines, %d tokens (%.1f ms)",
                      title, len(lyric_lines), len(tokens),
                      (time.perf_counter() - t0) * 1000)
        except Exception as exc:
            warnings.append(f"preprocessing failed: {exc}")
            return sig, warnings

        # --- themes ---------------------------------------------------------
        theme_raw: Dict[str, float] = {}
        try:
            t0 = time.perf_counter()
            theme_raw = self._detect_themes(norm, token_counter)
            total = sum(theme_raw.values()) or 1.0
            sig.themes = sorted(((n, s / total) for n, s in theme_raw.items()),
                                key=lambda kv: (-kv[1], kv[0]))[:3]
            log.debug("[%s] themes: %s (%.1f ms)", title, sig.themes,
                      (time.perf_counter() - t0) * 1000)
        except Exception as exc:
            warnings.append(f"theme detection failed: {exc}")

        # --- emotions -------------------------------------------------------
        emo_raw: Dict[str, float] = {}
        try:
            t0 = time.perf_counter()
            emo_raw = self._detect_emotions(tokens, norm)
            total = sum(emo_raw.values()) or 1.0
            sig.emotions = sorted(((n, s / total) for n, s in emo_raw.items()),
                                  key=lambda kv: (-kv[1], kv[0]))[:3]
            log.debug("[%s] emotions: %s (%.1f ms)", title, sig.emotions,
                      (time.perf_counter() - t0) * 1000)
        except Exception as exc:
            warnings.append(f"emotion detection failed: {exc}")

        # --- keywords ---------------------------------------------------------
        try:
            sig.keywords = self._extract_keywords(lyric_lines, norm,
                                                  Counter(content_tokens))
        except Exception as exc:
            warnings.append(f"keyword extraction failed: {exc}")

        # --- point of view + narrative style ---------------------------------
        try:
            sig.pov, sig.narrative_style = self._detect_pov_and_style(
                tokens, lyric_lines, token_counter)
        except Exception as exc:
            warnings.append(f"POV detection failed: {exc}")

        # --- structure --------------------------------------------------------
        try:
            sig.structure = self._analyze_structure(tokens, lyric_lines, sections,
                                                    content_tokens)
            sig.structure["theme_scores"] = {k: round(v, 2) for k, v in theme_raw.items()}
            sig.structure["emotion_scores"] = {k: round(v, 2) for k, v in emo_raw.items()}
            sig.structure["title_echo"] = self._title_echo(title, norm)
        except Exception as exc:
            warnings.append(f"structure analysis failed: {exc}")

        # --- evidence quotes ---------------------------------------------------
        if self.use_quotes:
            try:
                sig.quotes = self._select_quotes(lyric_lines, line_sections, sig)
            except Exception as exc:
                warnings.append(f"quote selection failed: {exc}")

        # --- overall valence ---------------------------------------------------
        try:
            sig.valence, sig.vader_compound = self._compute_valence(lyric_lines, sig)
        except Exception as exc:
            warnings.append(f"valence detection failed: {exc}")

        return sig, warnings

    # ------------------------------------------------------------------ #
    # Signal detectors
    # ------------------------------------------------------------------ #
    @staticmethod
    def _normalize(text: str) -> str:
        t = (text.replace("\u2019", "'").replace("\u2018", "'")
                 .replace("\u201c", '"').replace("\u201d", '"'))
        t = t.lower()
        t = re.sub(r"[^a-z0-9'\s]", " ", t)
        return " ".join(t.split())

    @staticmethod
    def _split_sections(lyrics: str) -> Tuple[List[str], List[str], List[str]]:
        """Split raw lyrics into (content lines, section labels, per-line labels).

        Per-line labels ("verse", "chorus", ...) let downstream stages weight
        hook/chorus lines more heavily when picking evidence quotes.
        """
        sections: List[str] = []
        lines: List[str] = []
        line_sections: List[str] = []
        current = ""
        for raw in lyrics.splitlines():
            line = raw.strip()
            if not line:
                continue
            match = SECTION_RE.match(line)
            if match:
                current = re.sub(r"\s+", "-", match.group(1).lower().strip())
                sections.append(current)
                continue
            lines.append(line)
            line_sections.append(current)
        return lines, sections, line_sections

    def _detect_themes(self, norm: str, token_counter: Counter) -> Dict[str, float]:
        lemmatize = (lambda w: w)
        if _try_init_nltk() and _NLTK_STATE["lemmatizer"] is not None:
            lemmatize = _NLTK_STATE["lemmatizer"].lemmatize
        with _NLP_LOCK:   # lazy corpus loads are not thread-safe
            lemma_counter = Counter()
            for w, c in token_counter.items():
                lemma_counter[lemmatize(w)] += c
                if w.endswith("'s") and len(w) > 3:
                    lemma_counter[w[:-2]] += c   # "heaven's" also counts as "heaven"
        padded = f" {norm} "
        scores: Dict[str, float] = {}
        for name, theme in THEMES.items():
            score = 0.0
            for kw in theme.keywords:
                if " " in kw:
                    c = padded.count(f" {kw} ")
                    if c:                      # cap so one phrase can't swamp
                        score += 1.6 * min(c, 3)
                else:
                    # lemma_counter already aggregates every token whose
                    # lemma equals the keyword ('loves' -> 'love'), so a
                    # separate token lookup would double-count exact hits.
                    weight = 0.5 if kw in GENERIC_WORDS else 1.0
                    score += weight * min(lemma_counter.get(lemmatize(kw), 0), 6)
            if score > 0:
                scores[name] = score
        return scores

    @staticmethod
    def _detect_emotions(tokens: List[str], norm: str) -> Dict[str, float]:
        scores: Dict[str, float] = {}
        for i, tok in enumerate(tokens):
            emo = WORD2EMO.get(tok)
            if emo is None:
                continue
            weight = 0.5 if tok in GENERIC_WORDS else 1.0
            prev = tokens[i - 1] if i else ""
            if prev in INTENSIFIERS:
                weight *= 1.35
            elif prev in DIMINISHERS:
                weight *= 0.7
            window = tokens[max(0, i - 3):i]
            negated = any(t in NEGATORS or t.endswith("n't") for t in window)
            if negated:
                flip = NEG_FLIP.get(emo)
                if flip:
                    scores[flip] = scores.get(flip, 0.0) + 0.7 * weight
            else:
                scores[emo] = scores.get(emo, 0.0) + weight
        if norm:                                  # multi-word lexicon entries
            padded = f" {norm} "
            for phrase, emo in PHRASE2EMO.items():
                c = padded.count(f" {phrase} ")
                if c:
                    scores[emo] = scores.get(emo, 0.0) + 1.2 * min(c, 3)
        return scores

    def _extract_keywords(self, lyric_lines: List[str], norm: str,
                          content_counter: Counter, top_k: int = 6) -> List[str]:
        """YAKE is run *per line* (so phrases never span line boundaries) and
        scores are aggregated by best hit; overlapping phrases are pruned.
        Falls back to term frequency when YAKE is unavailable."""
        scored: Dict[str, float] = {}
        if self.use_yake and _yake is not None and lyric_lines:
            try:
                extractor = _yake.KeywordExtractor(lan="en", n=3, dedupLim=0.8,
                                                   top=4, features=None)
                for line in lyric_lines:
                    # Feed YAKE the original line: it respects punctuation, so
                    # phrases never bridge a comma or sentence boundary.
                    if len(line.split()) < 3:
                        continue
                    for kw, score in extractor.extract_keywords(line):
                        k = " ".join(kw.lower().split())
                        if len(k) < 3 or k.replace(" ", "").isdigit():
                            continue
                        if all(w in STOPWORDS for w in k.split()):
                            continue
                        if len(k.split()) == 1 and k in WEAK_SINGLE_WORDS:
                            continue
                        if k not in scored or score < scored[k]:
                            scored[k] = score
            except Exception as exc:                # pragma: no cover
                log.debug("YAKE failed (%s); falling back to term frequency.", exc)

        # Best score first (YAKE: lower = better), then prune any keyword that
        # overlaps an already-kept one ('paper boats' vs 'paper boats tonight').
        out: List[str] = []
        for k, _s in sorted(scored.items(), key=lambda kv: (kv[1], kv[0])):
            if any(k in kept or kept in k for kept in out):
                continue
            out.append(k)
            if len(out) >= top_k:
                break
        if len(out) < 3:                            # tf fallback / padding
            ranked = sorted(content_counter.items(), key=lambda kv: (-kv[1], kv[0]))
            for word, _count in ranked:
                if len(word) > 3 and word not in out \
                        and not any(word in kept or kept in word for kept in out):
                    out.append(word)
                if len(out) >= top_k:
                    break
        return out[:top_k]

    @staticmethod
    def _detect_pov_and_style(tokens: List[str], lyric_lines: List[str],
                              token_counter: Counter) -> Tuple[str, str]:
        counts = {g: 0 for g in _PRONOUNS}
        for tok in tokens:
            group = _PRON_LOOKUP.get(tok)
            if group:
                counts[group] += 1
        total_pron = sum(counts.values())
        dominant = max(counts, key=lambda g: (counts[g], -list(counts).index(g)))
        if total_pron < 3 or counts[dominant] / total_pron < 0.4:
            pov = "mixed"
        else:
            pov = dominant

        n_lines = max(1, len(lyric_lines))
        imp_ratio = sum(token_counter.get(w, 0) for w in IMPERATIVES) / n_lines
        confessional_markers = any(token_counter.get(w, 0) > 0
                                   for w in ("confess", "honest", "truth", "admit",
                                             "secret", "regret"))
        sec_share = (counts["second_person"] / total_pron) if total_pron else 0.0

        # Capitalized mid-line words suggest named characters -> storytelling.
        names = set()
        cap_skip = {"i", "god", "jesus", "lord", "oh", "yeah", "tonight", "baby"}
        for line in lyric_lines[:40]:
            words = re.findall(r"[A-Za-z']+", line)
            for j in range(1, len(words)):
                w = words[j]
                if w[0].isupper() and w.lower() not in cap_skip \
                        and not words[j - 1].endswith((".", "!", "?")):
                    names.add(w)

        third_is_top = (counts["third_person"] >= 2
                        and all(counts["third_person"] > v
                                for g, v in counts.items() if g != "third_person"))
        if counts["first_plural"] >= max(2, 0.03 * len(tokens)) and imp_ratio >= 0.15:
            style = "anthemic"
        elif third_is_top and (counts["third_person"] >= 3 or len(names) >= 2):
            style = "storytelling"
        elif pov == "first_person" and confessional_markers:
            style = "confessional"
        elif pov == "second_person" or (sec_share >= 0.3 and imp_ratio >= 0.12):
            style = "direct_address"
        else:
            style = "reflective"
        return pov, style

    @staticmethod
    def _analyze_structure(tokens: List[str], lyric_lines: List[str],
                           sections: List[str],
                           content_tokens: List[str]) -> Dict[str, Any]:
        n_lines = len(lyric_lines)
        n_words = len(tokens)
        line_keys = [LyricDescriber._normalize(l) for l in lyric_lines]

        line_counter = Counter(k for k in line_keys if k)
        top_line, top_count = ("", 0)
        if line_counter:
            top_line, top_count = line_counter.most_common(1)[0]
        rep_share = (top_count / n_lines) if n_lines else 0.0

        rhyme_keys: List[str] = []
        for key in line_keys[:12]:
            parts = key.split()
            if parts:
                w = parts[-1].strip("'")
                rhyme_keys.append(w[-3:] if len(w) >= 3 else w)
        pairs = len(rhyme_keys) * (len(rhyme_keys) - 1) // 2
        key_counter = Counter(rhyme_keys)
        matches = sum(c * (c - 1) // 2 for c in key_counter.values() if c > 1)
        rhyme_density = (matches / pairs) if pairs else 0.0

        content_n = len(content_tokens)
        joined_lines = " ".join(lyric_lines)
        return {
            "n_lines": n_lines,
            "n_words": n_words,
            "avg_words_per_line": round(n_words / n_lines, 2) if n_lines else 0.0,
            "has_sections": bool(sections),
            "sections": list(sections),
            "unique_sections": list(dict.fromkeys(sections)),
            "top_repeated_line": top_line if top_count >= 2 else None,
            "top_line_count": top_count if top_count >= 2 else 0,
            "repetition_share": round(rep_share, 3),
            "rhyme_density": round(rhyme_density, 3),
            "vocab_richness": round(len(set(content_tokens)) / content_n, 3) if content_n else 0.0,
            "questions": joined_lines.count("?"),
            "exclamations": joined_lines.count("!"),
        }

    # ------------------------------------------------------------------ #
    # Evidence quotes + valence
    # ------------------------------------------------------------------ #
    def _title_echo(self, title: str, norm: str) -> Optional[str]:
        """Return the title fragment that genuinely repeats in the lyrics."""
        tnorm = self._normalize(title)
        words = [w for w in tnorm.split() if w not in STOPWORDS and len(w) > 2]
        if not words or not norm:
            return None
        padded = f" {norm} "
        phrase = " ".join(words)
        if len(words) > 1 and padded.count(f" {phrase} ") >= 2:
            return phrase
        for w in words:
            if padded.count(f" {w} ") >= 2:
                return w
        return None

    def _select_quotes(self, lyric_lines: List[str], line_sections: List[str],
                       sig: Signals, max_quotes: int = 2) -> List[str]:
        """Pick the most evocative lines to quote inside the description.

        A line is scored by non-generic emotion words, confident-theme keyword
        hits, concrete imagery nouns, chorus placement, a length sweet spot
        and (optionally) VADER sentiment intensity.  Near-duplicate lines are
        pruned so two quotes never paraphrase each other.
        """
        if not lyric_lines:
            return []
        theme_kws: set = set()
        raw = sig.structure.get("theme_scores", {})
        for name, _share in sig.themes:
            if raw.get(name, 0.0) >= 2.0:
                for kw in THEMES[name].keywords:
                    if kw not in GENERIC_WORDS:
                        theme_kws.add(kw)

        scored: List[Tuple[float, int, str]] = []
        seen: set = set()
        for idx, line in enumerate(lyric_lines):
            words = line.split()
            nw = len(words)
            if nw < 4 or nw > 18:
                continue
            key = self._normalize(line)
            if not key or key in seen:
                continue
            seen.add(key)
            toks = set(key.split())
            s = sum(1.0 for t in toks if t in WORD2EMO and t not in GENERIC_WORDS)
            padded_line = f" {key} "
            kw_hits = 0
            for kw in theme_kws:
                if " " in kw:
                    if f" {kw} " in padded_line:
                        kw_hits += 1
                elif kw in toks:
                    kw_hits += 1
            s += 1.2 * min(kw_hits, 3)
            s += 0.6 * min(sum(1 for t in toks if t in CONCRETE_NOUNS), 3)
            sec = line_sections[idx] if idx < len(line_sections) else ""
            if sec in ("chorus", "hook", "refrain", "post-chorus"):
                s += 0.8
            if 6 <= nw <= 13:
                s += 0.8
            elif nw > 13:
                s -= 0.5
            if _VADER is not None:
                try:
                    s += min(abs(_vader_compound(line)), 0.6)
                except Exception:                   # pragma: no cover
                    pass
            if s >= 1.0:
                scored.append((s, idx, line))

        if not scored:
            return []
        scored.sort(key=lambda x: (-x[0], x[1]))
        quotes: List[str] = []
        first_idx: Optional[int] = None
        for _s, idx, line in scored:
            # The second quote should widen the view, not sit right next to
            # the first one in the same verse.
            if first_idx is not None and abs(idx - first_idx) <= 1:
                continue
            if any(self._quote_overlap(line, q) for q in quotes):
                continue
            quotes.append(self._clean_quote(line))
            if first_idx is None:
                first_idx = idx
            if len(quotes) >= max_quotes:
                break
        return quotes

    @staticmethod
    def _quote_overlap(a: str, b: str) -> bool:
        ta = set(LyricDescriber._normalize(a).split())
        tb = set(LyricDescriber._normalize(b).split())
        if not ta or not tb:
            return True
        return len(ta & tb) / len(ta | tb) > 0.45

    @staticmethod
    def _clean_quote(line: str) -> str:
        line = re.sub(r"\s+", " ", line.replace('"', "'")).strip()
        words = line.split()
        if len(words) > 14:                 # trim at a clause boundary if we can
            cut = " ".join(words[:14])
            if "," in cut:
                cut = cut.rsplit(",", 1)[0]
            line = cut.rstrip(" ,;:-")
        line = line.rstrip(" ,;:.!?")
        # Drop a leading conjunction so embedded quotes read mid-sentence.
        if len(line.split()) >= 6 and line.lower().startswith(
                ("and ", "but ", "so ", "'cause ", "cause ", "then ", "now ")):
            line = line.split(" ", 1)[1]
        return line

    def _compute_valence(self, lyric_lines: List[str],
                         sig: Signals) -> Tuple[str, Optional[float]]:
        """Overall emotional polarity.  Priority: explicit emotion lexicon,
        then a confident polar theme (weak VADER reads on sparse poetic text
        are unreliable, so VADER only decides for neutral/absent themes),
        then optional VADER, then 'neutral'."""
        strong = self._strong_emotions(sig)
        if strong:
            top = strong[0][0]
            return ("pos" if top in POSITIVE_EMOTIONS else "neg"), None
        top = self._top_theme(sig)
        theme_val = THEME_VALENCE.get(top) if top else None
        if theme_val in ("pos", "neg"):
            return theme_val, None
        if _VADER is not None:
            comps = []
            for line in lyric_lines:
                if line.strip():
                    try:
                        comps.append(_vader_compound(line))
                    except Exception:               # pragma: no cover
                        pass
            if comps:
                mean = sum(comps) / len(comps)
                if mean >= 0.04:
                    return "pos", round(mean, 4)
                if mean <= -0.04:
                    return "neg", round(mean, 4)
                return "neutral", round(mean, 4)
        return "neutral", None

    # ------------------------------------------------------------------ #
    # Sentence builders.  Each returns one sentence; ``ctx`` carries the
    # shared writing state (already-used adjectives, sentence starts) so the
    # finished paragraph never repeats itself or clanks.
    # ------------------------------------------------------------------ #
    def _compose(self, title: str, artist: str, sig: Signals,
                 rng: random.Random) -> str:
        if sig.structure.get("n_words", 0) < 10:
            by = f" by {artist}" if artist else ""
            return (f'There is too little lyric text in "{title}"{by} to describe '
                    f"meaningfully — it reads as an instrumental, a snippet, or a "
                    f"data gap, and anything more specific would be guesswork.")
        ctx: Dict[str, Any] = {"used": set(), "the_starts": 0}
        target = self.target_sentences
        sentences: List[str] = [
            self._sentence_opener(title, artist, sig, rng, ctx),
            self._sentence_mood(sig, rng, ctx),
        ]
        if target > 2:
            # Fill the middle slots (subject -> mood -> [evidence, voice,
            # structure]) then close.  Evidence is the most valuable middle
            # sentence; voice and structure may swap places for variety.
            middles = [self._sentence_evidence, self._sentence_voice,
                       self._sentence_structure]
            if rng.random() < 0.5:
                middles[1], middles[2] = middles[2], middles[1]
            for builder in middles:
                if len(sentences) >= target - 1:
                    break
                sentence = builder(sig, rng, ctx)
                if sentence and sentence not in sentences:
                    sentences.append(sentence)
            closer = self._sentence_closer(sig, rng, ctx)
            if closer and closer not in sentences:
                sentences.append(closer)
        while len(sentences) < target:
            pad = rng.choice(FALLBACK_TAILS)
            if pad not in sentences:
                sentences.append(pad)
        return _polish(" ".join(sentences))

    # -- shared writer-state helpers ------------------------------------ #
    @staticmethod
    def _pick_adj(rng: random.Random, pool: Sequence[str], ctx: Dict[str, Any]) -> str:
        """Choose an adjective that has not been used yet in this paragraph."""
        available = [a for a in pool if a not in ctx["used"]]
        if not available:
            available = list(pool)
        adj = rng.choice(available)
        ctx["used"].add(adj)
        return adj

    @staticmethod
    def _vary(rng: random.Random, variants: Sequence[str], ctx: Dict[str, Any]) -> Optional[str]:
        """Pick a template variant, avoiding too many 'The ...' sentence
        starts so the paragraph doesn't fall into a metronome rhythm."""
        if not variants:
            return None
        pool = list(variants)
        if ctx.get("the_starts", 0) >= 2:
            alt = [v for v in variants if not v.startswith("The ")]
            if alt:
                pool = alt
        choice = rng.choice(pool)
        if choice.startswith("The "):
            ctx["the_starts"] = ctx.get("the_starts", 0) + 1
        return choice

    @staticmethod
    def _filter_variants(variants: Sequence[str], ctx: Dict[str, Any]) -> List[str]:
        """Drop variants that reuse a significant word already spent."""
        used = ctx.get("used", set())
        if not used:
            return list(variants)
        ok = [v for v in variants
              if not any(w in used for w in re.findall(r"[a-z]{5,}", v))]
        return ok or list(variants)

    # -- signal gates ----------------------------------------------------- #
    def _strong_emotions(self, sig: Signals) -> List[Tuple[str, float]]:
        raw = sig.structure.get("emotion_scores", {})
        return [(n, s) for n, s in sig.emotions
                if raw.get(n, 0.0) >= 2.0 and s >= 0.25]

    def _top_theme(self, sig: Signals) -> Optional[str]:
        raw = sig.structure.get("theme_scores", {})
        if sig.themes and raw.get(sig.themes[0][0], 0.0) >= 2.0:
            return sig.themes[0][0]
        return None

    def _mood_flavor(self, sig: Signals) -> str:
        """Blend detected valence with the theme's valence: a positive read
        on a nostalgic theme is 'golden', not 'uplifting'; negativity under a
        happy theme is wistful rather than plain sad."""
        val = sig.valence or "neutral"
        if self._strong_emotions(sig):
            return val
        top = self._top_theme(sig)
        theme_val = THEME_VALENCE.get(top) if top else None
        if val == "pos" and theme_val == "neg":
            return "neg_wistful"
        if val == "pos" and theme_val == "neutral":
            return "pos_quiet"
        if val == "neg" and theme_val == "pos":
            return "neg_wistful"
        return val

    def _theme_np(self, sig: Signals, rng: random.Random,
                  avoid: Optional[set] = None) -> str:
        """A noun phrase for the top theme, steering clear of words already
        used (e.g. 'quietly devastating' style vs 'quiet devastation' np)."""
        top = self._top_theme(sig)
        if not top:
            return rng.choice(GENERIC_NPS)
        nps = list(THEMES[top].nps)
        if avoid:
            avoid_stems = {w[:5] for w in avoid}
            filtered = [np for np in nps
                        if not ({w[:5] for w in re.findall(r"[a-z]{4,}", np)}
                                & avoid_stems)]
            if filtered:
                nps = filtered
        return rng.choice(nps)

    def _style_adjective(self, sig: Signals, rng: random.Random,
                         ctx: Dict[str, Any]) -> str:
        strong = self._strong_emotions(sig)
        if strong:
            return self._pick_adj(rng, STYLE_ADJS[strong[0][0]], ctx)
        return self._pick_adj(rng, VALENCE_STYLE[self._mood_flavor(sig)], ctx)

    def _form(self, sig: Signals, rng: random.Random) -> str:
        st = sig.structure
        if st.get("has_sections"):
            pool: Tuple[str, ...] = ("song", "track", "single")
        elif st.get("rhyme_density", 0.0) >= 0.25:
            pool = ("ballad", "ballad-style piece")
        else:
            pool = ("piece", "lyric", "composition")
        return rng.choice(pool)

    # -- individual sentences ---------------------------------------------- #
    def _sentence_opener(self, title: str, artist: str, sig: Signals,
                         rng: random.Random, ctx: Dict[str, Any]) -> str:
        style = self._style_adjective(sig, rng, ctx)
        form = self._form(sig, rng)
        top = self._top_theme(sig)
        np_ = self._theme_np(sig, rng, avoid=set(re.findall(r"[a-z]{4,}", style)))
        verb = rng.choice(SENTENCE_VERBS)
        eligible = [tpl for need_artist, need_theme, tpl in OPENER_TEMPLATES
                    if (artist or not need_artist) and (top or not need_theme)]
        tpl = rng.choice(eligible)
        return tpl.format(t=title, by=f" by {artist}" if artist else "",
                          artist=artist or "the writer", aan=_a_an(style),
                          style=style, form=form, np=np_, verb=verb)

    def _sentence_mood(self, sig: Signals, rng: random.Random,
                       ctx: Dict[str, Any]) -> str:
        strong = self._strong_emotions(sig)
        if not strong:
            flavor = self._mood_flavor(sig)
            if flavor == "neutral" and rng.random() < 0.35:
                variants = list(NEUTRAL_MOOD_TEMPLATES)
            else:
                adj = self._pick_adj(rng, VALENCE_MOOD[flavor]["adjs"], ctx)
                detail = VALENCE_MOOD[flavor]["detail"]
                variants = [
                    f"The mood is {adj} — {detail}.",
                    f"Emotionally, it stays {adj}: {detail}.",
                    f"The overall tone is {adj} — {detail}.",
                ]
            return self._vary(rng, variants, ctx)

        e1 = strong[0][0]
        n1 = EMOTION_NOUNS[e1]
        a1 = self._pick_adj(rng, MOOD[e1]["adjs"], ctx)
        detail = MOOD[e1]["detail"]
        raw = sig.structure.get("emotion_scores", {})

        if len(strong) >= 2:
            e2 = strong[1][0]
            n2 = EMOTION_NOUNS[e2]
            a2 = self._pick_adj(rng, MOOD[e2]["adjs"], ctx)
            if (frozenset((e1, e2)) in OPPOSING_EMOTION_PAIRS
                    and raw.get(e1, 0.0) >= 2.5 and raw.get(e2, 0.0) >= 2.5):
                variants = [
                    f"There is a genuine push-pull here: {n1} on the surface, "
                    f"{n2} underneath.",
                    f"The emotional weather splits the difference — {n1} and "
                    f"{n2} take turns holding the mic.",
                    f"It keeps one foot in {n1} and the other in {n2}, and the "
                    f"tension is the point.",
                ]
            else:
                variants = [
                    f"The mood is {a1}, with an undercurrent of {n2}.",
                    f"Emotionally, it runs {a1} ({detail}), tipping toward "
                    f"{n2} in places.",
                    f"The tone stays {a1} from first line to last, shading "
                    f"into {a2} at the edges.",
                    f"Above all, the feeling is {n1} — {detail} — with {n2} "
                    f"flashes underneath.",
                ]
            return self._vary(rng, variants, ctx)

        variants = [
            f"The mood is {a1} throughout — {detail}.",
            f"Emotionally, it runs {a1}: {detail}.",
            f"The tone stays {a1} from first line to last.",
            f"Above all, the feeling is {n1} — {detail}.",
        ]
        return self._vary(rng, variants, ctx)

    def _sentence_evidence(self, sig: Signals, rng: random.Random,
                           ctx: Dict[str, Any]) -> Optional[str]:
        """Anchor the description in the actual words: quote the strongest
        line(s), or fall back to the title echo / extracted keywords."""
        quotes = list(sig.quotes)
        echo = sig.structure.get("title_echo")
        if quotes and echo and rng.random() < 0.2:
            quotes = []                      # occasionally prefer the title echo

        if quotes:
            top = self._top_theme(sig)
            if len(quotes) >= 2:
                q1, q2 = quotes[0], quotes[1]
                variants = [
                    f'Images like "{q1}" and "{q2}" carry most of the weight.',
                    f'Two moments stand out: "{q1}", and "{q2}".',
                    f'The writing reaches for pictures like "{q1}" and "{q2}" '
                    f"and lets them speak.",
                ]
            else:
                q = quotes[0]
                variants = [
                    f'The feeling lands hardest in lines like "{q}".',
                    f'It shows most clearly in imagery like "{q}".',
                    f'The line "{q}" does much of the emotional heavy lifting.',
                    f'Nowhere does it land harder than here: "{q}".',
                ]
                if top:
                    label = THEMES[top].label
                    variants.append(
                        f'That {label} current runs strongest through "{q}".')
            return self._vary(rng, self._filter_variants(variants, ctx), ctx)

        if echo:
            variants = [
                f'The title image, "{echo}", returns like a refrain, and '
                f"everything else arranges itself around it.",
                f'Everything in the lyric points back to the title image of "{echo}".',
            ]
            return self._vary(rng, self._filter_variants(variants, ctx), ctx)

        kws = [f"'{k}'" for k in sig.keywords if k][:3]
        if kws:
            joined = _join_natural(kws)
            variants = [
                f"Small, concrete details ({joined}) do much of the emotional work.",
                f"Specific images — {joined} — anchor the bigger feeling.",
                f"The writing leans on tangible details like {joined} to stay grounded.",
            ]
            return self._vary(rng, self._filter_variants(variants, ctx), ctx)
        return None

    def _sentence_voice(self, sig: Signals, rng: random.Random,
                        ctx: Dict[str, Any]) -> str:
        pov = POV_PHRASES.get(sig.pov, POV_PHRASES["mixed"])
        tail = NARRATIVE_TAILS.get(sig.narrative_style, NARRATIVE_TAILS["reflective"])
        variants = [
            f"The narrator {pov}, {tail}.",
            f"It plays out {tail}, through a narrator who {pov}.",
            f"It reads {tail}; the narrator {pov}.",
        ]
        # Avoid "short story ... story unfolds" style double wording.
        clash = ({w for w in re.findall(r"[a-z]{5,}", pov)}
                 & {w for w in re.findall(r"[a-z]{5,}", tail)})
        if clash:
            variants = [v for v in variants if ";" not in v][:2] or variants
        return self._vary(rng, self._filter_variants(variants, ctx), ctx)

    def _sentence_structure(self, sig: Signals, rng: random.Random,
                            ctx: Dict[str, Any]) -> Optional[str]:
        st = sig.structure
        n_lines = int(st.get("n_lines", 0))
        if n_lines < 4:
            return None
        avg = float(st.get("avg_words_per_line", 0.0))
        avg0 = max(1, int(round(avg)))
        rhyme_density = float(st.get("rhyme_density", 0.0))
        rep_share = float(st.get("repetition_share", 0.0))
        top_count = int(st.get("top_line_count", 0))

        n = _humanize_int(n_lines)
        rhyme_c = ""
        if rhyme_density >= 0.25:
            rhyme_c = ", the rhymes clicking into place with intent"
        elif rhyme_density >= 0.12:
            rhyme_c = ", with rhyme surfacing now and then"
        rep_c = ""
        if rep_share >= 0.25:
            rep_c = ", and a refrain keeps pulling everything back to center"
        elif top_count >= 3:
            rep_c = ", and one repeated line acts as the song's spine"
        pace = ("spare and unhurried" if avg <= 6
                else "dense and image-heavy" if avg >= 10 else "evenly paced")

        variants = [
            f"Its {n} lines average about {avg0} words each{rhyme_c}{rep_c}.",
            f"Structurally, it is {n} lines of {pace} writing{rhyme_c}{rep_c}.",
            f"The writing is {pace} — {n} lines, roughly {avg0} words "
            f"each{rhyme_c}.",
        ]
        uniq = st.get("unique_sections") or []
        if len(uniq) >= 2:
            labels = "/".join(uniq[:3]) + ("/..." if len(uniq) > 3 else "")
            variants.append(f"A {labels} layout frames it all: {n} lines, "
                            f"{pace}{rhyme_c}{rep_c}.")
        return self._vary(rng, self._filter_variants(variants, ctx), ctx)

    def _sentence_closer(self, sig: Signals, rng: random.Random,
                         ctx: Dict[str, Any]) -> Optional[str]:
        flavor = self._mood_flavor(sig)
        effect = rng.choice(EFFECT_POOLS[flavor])
        secondary = None
        raw = sig.structure.get("theme_scores", {})
        if len(sig.themes) > 1:
            name2, share2 = sig.themes[1]
            if raw.get(name2, 0.0) >= 2.0 and share2 >= 0.2:
                secondary = rng.choice(THEMES[name2].nps)
        sec_c = ""
        if secondary:
            sec_c = rng.choice((
                f", and under it all there is {secondary}",
                f", with {secondary} threaded all the way through",
            ))
        variants = [
            f"All told, it lands like {effect}{sec_c}.",
            f"Taken as a whole, the effect is {effect}{sec_c}.",
            f"It adds up to something like {effect}{sec_c}.",
            f"What lingers afterward is {effect}{sec_c}.",
        ]
        return self._vary(rng, self._filter_variants(variants, ctx), ctx)

    # ------------------------------------------------------------------ #
    # Plumbing
    # ------------------------------------------------------------------ #
    def _song_rng(self, title: str, artist: str, lyrics: str) -> random.Random:
        if self.deterministic:
            material = f"{self.seed}\x1f{title}\x1f{artist}\x1f{lyrics}"
            digest = hashlib.sha256(material.encode("utf-8")).hexdigest()
            return random.Random(int(digest[:16], 16))
        return random.Random(int.from_bytes(os.urandom(8), "big"))

    @staticmethod
    def _looks_single(songs: Any) -> bool:
        if isinstance(songs, dict):
            return True
        if isinstance(songs, (tuple, list)):
            if len(songs) == 3 and all(isinstance(x, str) for x in songs):
                return True
            if all(isinstance(x, (dict, tuple, list)) for x in songs):
                return False
        return False

    @staticmethod
    def _normalize_song(song: Any) -> Tuple[str, str, str]:
        if isinstance(song, dict):
            parts = (song.get("title"), song.get("artist"),
                     song.get("lyrics", song.get("text")))
        elif isinstance(song, (tuple, list)) and len(song) == 3:
            parts = tuple(song)
        else:
            raise ValueError(f"Song entry must be a (title, artist, lyrics) tuple "
                             f"or a dict; got: {type(song).__name__}")
        title, artist, lyrics = ("" if p is None else str(p) for p in parts)
        if not title.strip():
            raise ValueError("song title is empty")
        return title.strip(), artist.strip(), lyrics.strip()

    def _error_result(self, song: Any, exc: Exception) -> Description:
        try:
            title, artist, _ = self._normalize_song(song)
        except Exception:
            title, artist = "(unparseable entry)", ""
        return Description(title=title, artist=artist or "(unknown artist)",
                           description="", mode="deterministic" if self.deterministic
                           else "non-deterministic", seed=None, signals=Signals(),
                           duration_ms=0.0, warnings=[], error=str(exc))

    def _setup_logging(self) -> None:
        level = (logging.WARNING, logging.INFO, logging.DEBUG)[min(self.verbose, 2)]
        logger = logging.getLogger("lyricaps")
        logger.setLevel(level)
        logger.propagate = False
        if not logger.handlers:
            handler = logging.StreamHandler(sys.stderr)
            handler.setFormatter(logging.Formatter(
                "%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S"))
            logger.addHandler(handler)


# ---------------------------------------------------------------------------
# Demo dataset -- original mini-lyrics written for this script (no copyright).
# ---------------------------------------------------------------------------
DEMO_SONGS: List[Tuple[str, str, str]] = [
    ("Paper Boats", "L. Marlowe", textwrap.dedent("""\
        I folded all your letters into paper boats tonight
        set them on the river where we used to watch the light
        the water took them slowly, like it takes most things from me
        I stood there in the shallow end of every memory

        you said that you were leaving when the winter came around
        I kept your sweater hanging like you'd never left this town
        now the porch light doesn't flicker and the coffee's brewed for one
        and I'm learning how to say goodbye to what we had begun

        so sail away, sail away, my paper boats tonight
        carry every word I couldn't say across the waterline
    """)),
    ("Neon Hours", "The Static Hearts", textwrap.dedent("""\
        [Verse 1]
        Put your worries in the closet, leave your name badge at the door
        the DJ is spinning static like a heartbeat on the floor
        [Pre-Chorus]
        And we don't need a reason when the bass is coming through
        [Chorus]
        'Cause tonight we're neon, glowing in the dark
        hands up like lightning, wired to the spark
        we'll dance until the streetlights all go out
        tonight we're neon, hear the whole town shout
    """)),
    ("Salt", "June Casserly", textwrap.dedent("""\
        There's an ocean in the doorway where you used to stand
        seven hundred miles of nothing between where I am
        and the phone keeps on ringing in an empty room
        I keep dialing your number just to hear it move

        if distance is a rumor, then the rumor must be true
        'cause I taste salt on everything that doesn't taste like you
        come back, come back, the kettle's going cold
        I'm saving all my stories for the ones I haven't told
    """)),
    ("Kingdom Come", "Eli Stone Choir", textwrap.dedent("""\
        I was down to my last coin of hope at the bottom of the well
        when a voice like morning thunder gave my weary feet a spell
        it said rise up, weary pilgrim, put your burdens on the rock
        grace will find you in the valley, grace will meet you on the dock

        hallelujah in the morning, hallelujah in the rain
        every scar becomes a sunrise when you call on heaven's name
        so we rise up, we rise up, with the dawn inside our chest
        the kingdom isn't coming, friend -- the kingdom's what we bless
    """)),
    ("Two-Faced Weather", "Ruby Vane", textwrap.dedent("""\
        You smiled like Sunday morning and you lied like Friday night
        told me I was the only one while her jacket hung in sight
        now I'm burning all the photographs and every borrowed key
        you can keep the version of me that believed in you and me

        liar, liar, your house is made of glass
        I hope the storm you built comes back
        and when it breaks, don't call my name
        I've had enough, I'm done with games
    """)),
    ("Grandmother's Kitchen", "Hollis Frey", textwrap.dedent("""\
        Flour on the windowsill and cinnamon on the radio
        Sunday morning sunlight through the curtains of that old house
        she would hum a song her mother hummed a hundred years ago
        and the whole world fit inside a kitchen full of dough

        I remember every summer like a photograph I keep
        those were the days when time moved slow and life was cheap
    """)),
    ("Untitled (Instrumental)", "Gray Motif", "(instrumental)"),
]


# ---------------------------------------------------------------------------
# CSV / selftest / CLI
# ---------------------------------------------------------------------------
def load_songs_from_csv(path: Union[str, Path], title_col: str = "title",
                        artist_col: str = "artist",
                        lyrics_col: str = "lyrics") -> List[Tuple[str, str, str]]:
    """Load songs from a CSV.  Column names are matched case-insensitively and
    fall back to common aliases (song, track, text, ...)."""
    songs: List[Tuple[str, str, str]] = []
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fieldnames = [fn for fn in (reader.fieldnames or []) if fn]
        if not fieldnames:
            raise ValueError(f"CSV '{path}' has no header row")

        def pick(preferred: str, aliases: Tuple[str, ...]) -> Optional[str]:
            wanted = {preferred.lower()} | set(aliases)
            for fn in fieldnames:
                if fn.strip().lower() in wanted:
                    return fn
            return None

        tcol = pick(title_col, ("title", "song", "song_title", "track", "name"))
        acol = pick(artist_col, ("artist", "singer", "band", "performer"))
        lcol = pick(lyrics_col, ("lyrics", "lyric", "text", "song_lyrics"))
        if not (tcol and lcol):
            raise ValueError(f"CSV '{path}' must contain title and lyrics columns "
                             f"(found: {fieldnames})")
        for i, row in enumerate(reader):
            title = (row.get(tcol) or f"Untitled {i + 1}").strip()
            artist = (row.get(acol) or "Unknown Artist").strip() if acol else "Unknown Artist"
            lyrics = (row.get(lcol) or "").strip()
            songs.append((title, artist, lyrics))
    return songs


def _all_style_adjectives() -> set:
    """Every adjective the composer can pick, for the repetition self-test."""
    pool = set(FALLBACK_STYLE)
    for pool_ in STYLE_ADJS.values():
        pool.update(pool_)
    for pool_ in VALENCE_STYLE.values():
        pool.update(pool_)
    for m in MOOD.values():
        pool.update(m["adjs"])
    for m in VALENCE_MOOD.values():
        pool.update(m["adjs"])
    return pool


def run_selftest(verbose: int = 0) -> bool:
    """Verify determinism, batch/single consistency, non-determinism,
    grammar and output-quality invariants."""
    print("Running lyricaps self-tests ...")
    ok = True
    song = DEMO_SONGS[0]

    d_a = LyricDescriber(deterministic=True, seed=7, verbose=verbose, show_progress=False)
    d_b = LyricDescriber(deterministic=True, seed=7, verbose=verbose, show_progress=False)
    r_a, r_b = d_a.describe_one(song), d_b.describe_one(song)
    det_ok = r_a.description == r_b.description
    ok &= det_ok
    print(f"  [{'PASS' if det_ok else 'FAIL'}] deterministic: two fresh runs are identical")

    d_c = LyricDescriber(deterministic=True, seed=999, show_progress=False)
    r_c = d_c.describe_one(song)
    print(f"  [{'PASS' if r_a.description != r_c.description else 'WARN'}] "
          f"different global seed produces different wording")

    batch = LyricDescriber(deterministic=True, seed=7, show_progress=False).describe(
        list(DEMO_SONGS), workers=4)
    svb_ok = (not batch[0].error) and batch[0].description == r_a.description
    ok &= svb_ok
    print(f"  [{'PASS' if svb_ok else 'FAIL'}] single-song result == batch result (order preserved)")

    nd1 = LyricDescriber(deterministic=False, show_progress=False).describe_one(song)
    nd2 = LyricDescriber(deterministic=False, show_progress=False).describe_one(song)
    print(f"  [{'PASS' if nd1.description != nd2.description else 'WARN'}] "
          f"non-deterministic: two runs differ")

    json_ok = all(isinstance(r.as_dict(), dict) for r in batch)
    ok &= json_ok
    print(f"  [{'PASS' if json_ok else 'FAIL'}] every result is JSON-serializable")

    gram_cases = (("euphoric", "a"), ("uplifting", "an"), ("evocative", "an"),
                  ("striking", "a"), ("unhurried", "an"), ("acid-edged", "an"))
    gram_ok = all(_a_an(w) == art for w, art in gram_cases)
    ok &= gram_ok
    print(f"  [{'PASS' if gram_ok else 'FAIL'}] a/an grammar (incl. 'a euphoric')")

    lyr_by_title = {t: LyricDescriber._normalize(l) for t, _a, l in DEMO_SONGS}
    quote_ok = True
    n_quoted = 0
    for r in batch:
        if r.error or not r.signals.quotes:
            continue
        n_quoted += 1
        norm_lyr = lyr_by_title.get(r.title, "")
        for q in r.signals.quotes:
            if LyricDescriber._normalize(q) not in norm_lyr:
                quote_ok = False
    ok &= quote_ok
    print(f"  [{'PASS' if quote_ok else 'FAIL'}] every quoted line appears "
          f"verbatim in its lyrics ({n_quoted} songs quoted)")

    adj_pool = _all_style_adjectives()
    adj_bad = []
    for r in batch:
        if r.error:
            continue
        for adj in adj_pool:
            if len(re.findall(r"\b" + re.escape(adj) + r"\b", r.description)) >= 2:
                adj_bad.append((r.title, adj))
    adj_ok = not adj_bad
    ok &= adj_ok
    print(f"  [{'PASS' if adj_ok else 'FAIL'}] no style adjective repeats inside "
          f"one description" + (f" (violations: {adj_bad})" if adj_bad else ""))

    lyrical = [r for r in batch if not r.error and r.title != "Untitled (Instrumental)"]
    depth_ok = all(len(r.description.split()) >= 45 for r in lyrical)
    ok &= depth_ok
    print(f"  [{'PASS' if depth_ok else 'FAIL'}] every lyrical demo description is "
          f"substantive (>= 45 words)")

    print("Self-test:", "ALL PASSED" if ok else "FAILURES PRESENT")
    return ok


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lyricaps",
        description="Synthetic, natural-sounding lyric description generator "
                    "(offline, hybrid NLP).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            examples:
              python lyricaps.py --demo
              python lyricaps.py --selftest
              python lyricaps.py --single --title "Salt" --artist "J. Casserly" --lyrics "..."
              python lyricaps.py --csv songs.csv --out descriptions.json
              python lyricaps.py --csv songs.csv --non-deterministic -v --workers 8
              python lyricaps.py --demo --no-quotes --sentences 6
            """))
    parser.add_argument("--demo", action="store_true", help="run on the built-in demo dataset")
    parser.add_argument("--selftest", action="store_true", help="run determinism/quality self-tests")
    parser.add_argument("--csv", help="CSV file with title/artist/lyrics columns")
    parser.add_argument("--title-col", default="title", help="CSV title column (default: title)")
    parser.add_argument("--artist-col", default="artist", help="CSV artist column (default: artist)")
    parser.add_argument("--lyrics-col", default="lyrics", help="CSV lyrics column (default: lyrics)")
    parser.add_argument("--single", action="store_true",
                        help="treat --title/--artist/--lyrics as one song")
    parser.add_argument("--title", default="", help="song title (single-song mode)")
    parser.add_argument("--artist", default="", help="artist name (single-song mode)")
    parser.add_argument("--lyrics", default="", help="lyric text (single-song mode)")
    parser.add_argument("--lyrics-file", help="read lyric text from this file instead")
    parser.add_argument("--non-deterministic", dest="deterministic",
                        action="store_false", help="vary wording on every run")
    parser.add_argument("--seed", type=int, default=42, help="global RNG seed (default: 42)")
    parser.add_argument("--sentences", type=int, default=4,
                        help="target description length in sentences, 2-6 (default: 4)")
    parser.add_argument("--workers", type=int, default=None, help="thread count for batch runs")
    parser.add_argument("--no-quotes", action="store_true",
                        help="do not quote lyric lines inside descriptions")
    parser.add_argument("-v", "--verbose", action="count", default=0,
                        help="-v per-song summaries, -vv full debug")
    parser.add_argument("--no-progress", action="store_true", help="hide the tqdm progress bar")
    parser.add_argument("--out", help="write results as JSON to this file")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    describer = LyricDescriber(deterministic=args.deterministic, seed=args.seed,
                               target_sentences=args.sentences,
                               max_workers=args.workers, verbose=args.verbose,
                               show_progress=not args.no_progress,
                               use_quotes=not args.no_quotes)

    if args.selftest:
        return 0 if run_selftest(args.verbose) else 1

    if args.demo:
        songs: Any = list(DEMO_SONGS)
        label = "demo dataset"
    elif args.csv:
        songs = load_songs_from_csv(args.csv, args.title_col, args.artist_col, args.lyrics_col)
        label = args.csv
    elif args.single or args.title or args.lyrics or args.lyrics_file:
        lyrics = args.lyrics or (Path(args.lyrics_file).read_text(encoding="utf-8")
                                 if args.lyrics_file else "")
        songs = (args.title or "Untitled", args.artist, lyrics)
        label = "single song"
    else:
        _build_parser().print_help()
        return 0

    mode = "deterministic" if describer.deterministic else "non-deterministic"
    n_songs = len(songs) if isinstance(songs, list) else 1
    print(f"lyricaps v{__version__} | mode={mode} | seed={describer.seed} "
          f"| input={label} | songs={n_songs}")

    result = describer.describe(songs)
    results = result if isinstance(result, list) else [result]

    for r in results:
        print("=" * 78)
        print(f"{r.artist} - {r.title}")
        print("-" * 78)
        print(r.description if not r.error else f"[error] {r.error}")
        themes = ", ".join(f"{n} ({s:.0%})" for n, s in r.signals.themes[:2]) or "n/a"
        emotions = ", ".join(f"{n} ({s:.0%})" for n, s in r.signals.emotions[:2]) or "n/a"
        keywords = ", ".join(r.signals.keywords[:5]) or "n/a"
        print(f"  signals: themes: {themes} | emotions: {emotions} "
              f"| valence: {r.signals.valence}")
        print(f"           keywords: {keywords} | pov: {r.signals.pov} "
              f"| style: {r.signals.narrative_style}")
        if r.signals.quotes:
            print(f"           quotes: {' | '.join(r.signals.quotes)}")
        if r.warnings:
            print(f"  warnings: {'; '.join(r.warnings)}")
    print("=" * 78)

    if args.out:
        payload = [r.as_dict() for r in results]
        Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                  encoding="utf-8")
        print(f"JSON results written to {args.out}")
    return 0


__all__ = ["LyricDescriber", "Description", "Signals", "DEMO_SONGS",
           "load_songs_from_csv", "run_selftest", "__version__"]

if __name__ == "__main__":
    sys.exit(main())

###################################################################################

print('Module is loaded!')
print('Enjoy! :)')
print('=' * 70)

###################################################################################
# This is the end of the Lyrics Caps Python module
###################################################################################