"""Pure-text normalization for noisy ASR transcripts.

Extracted from the newton-vla-demo voice module: everything here is
side-effect-free text processing (no microphone, no network), so the
cognition layer can replay noisy transcripts without audio dependencies.
"""

from __future__ import annotations

import difflib
import math
import re
from collections import Counter, defaultdict

# ---------------------------------------------------------------------------
# Fuzzy vocabulary matching
# ---------------------------------------------------------------------------
# Google Speech doesn't know about our tiny demo vocabulary, so it happily
# hands back things like "peter ride" instead of "pick red" or "flower" for
# "tower". We normalize the transcript in two passes:
#
#   1) A hand-tuned phonetic table of known mishears (exact replacements).
#   2) difflib fuzzy matching against the full vocab with a low cutoff, so
#      any near-miss also gets snapped.
#
# Typed-text commands bypass this — only voice transcripts go through it.

_PHONETIC_MAP: dict[str, str] = {
    # pick / grab
    "peter": "pick", "pete": "pick", "peak": "pick", "peaked": "pick",
    "pink": "pick", "picked": "pick", "picks": "pick", "pig": "pick",
    "bic": "pick", "bick": "pick", "beak": "pick",
    "grabbed": "grab", "grab": "grab", "crab": "grab",
    "take": "pick", "taken": "pick", "taker": "pick", "taco": "pick",
    "lift": "pick", "left": "pick",
    # place / put
    "placed": "place", "plays": "place", "plates": "place",
    "putt": "put", "puts": "put", "boot": "put", "put": "put",
    "drop": "put", "dropped": "put",
    # stack
    "stuck": "stack", "stick": "stack", "sack": "stack", "stocks": "stack",
    "tack": "stack", "stacker": "stack", "stacked": "stack",
    "tar": "stack", "star": "stack", "start": "stack", "stark": "stack",
    # tower
    "flower": "tower", "power": "tower", "hour": "tower", "toilet": "tower",
    # build
    "built": "build", "bilt": "build", "bill": "build",
    # home
    "homes": "home", "omg": "home", "own": "home",
    # red
    "ride": "red", "read": "red", "dread": "red", "rad": "red",
    "ready": "red", "reddit": "red", "rate": "red", "head": "red",
    # green
    "grain": "green", "grin": "green", "crane": "green", "queen": "green",
    "clean": "green", "scream": "green", "greens": "green",
    # blue
    "blew": "blue", "glue": "blue", "below": "blue", "clue": "blue",
    "flu": "blue", "true": "blue",
    # yellow
    "yelp": "yellow", "yell": "yellow", "mellow": "yellow", "fellow": "yellow",
    "hello": "yellow", "yall": "yellow",
    # glue words
    "block": "block", "blocks": "block", "cube": "block", "cubes": "block",
    "box": "block", "boxes": "block", "brick": "block",
}

_VOCAB: tuple[str, ...] = (
    "pick", "grab", "take", "lift", "get",
    "put", "place", "drop", "set",
    "stack", "tower", "build", "pile",
    "drive", "move", "go", "roll", "travel",
    "left", "right", "forward", "back", "reverse",
    "home", "rest", "reset",
    "red", "green", "blue", "yellow",
    "up", "the", "on", "at", "a", "an", "of", "with", "and",
    "to", "from", "into", "block", "cube", "meter", "meters",
)

# Disfluencies that natural spoken input peppers between content words.
# Stripping these BEFORE phonetic mapping is a strict Pareto improvement —
# see research/voice_correction/REPORT_W1.md §4.3:
# B5 (filter + learned phonetic) beats B4 (no filter) by +14 pp Command
# Accuracy on the synthetic benchmark and is simultaneously faster because
# stripping tokens shortens the list scanned by `difflib`.
# Intentionally excludes articles (a / an / the) — parser tolerates them and
# they carry domain context (e.g. "the red one" vs "red" as an isolated tag).
_FILLERS: frozenset[str] = frozenset({
    "um", "uh", "uhh", "er", "erm", "ah", "hmm",
    "like", "so", "well", "actually",
})


# ---------------------------------------------------------------------------
# Bigram language model for context-aware reranking
# ---------------------------------------------------------------------------
# Trained on the 49 canonical demo command templates. When a noisy token has
# multiple close edit-distance matches in vocab, the bigram context picks the
# one that fits the surrounding sentence — replacing the previous "first
# difflib match wins" tiebreaker. This is the B6/B7 reranking from the
# voice-correction research.
#
# Why this matters operationally: a non-native speaker who says "the rate
# block" gets difflib candidates {red, reset, rest} for "rate"; under the
# bigram LM, "the red block" outscores "the reset block" because the LM has
# only seen the former in training.

_DEMO_TEMPLATES: tuple[str, ...] = (
    "build a tower from blue green and yellow",
    "build a tower from green yellow and blue",
    "drive forward", "drive left", "drive to the red cube",
    "drop it back", "drop it right",
    "go home",
    "go to the green block", "go to the red block", "go to the yellow block",
    "grab the green cube", "grab the red cube",
    "lift the blue block", "lift the green block",
    "lift the red block", "lift the yellow block",
    "move back", "move right",
    "pick blue", "pick green", "pick red", "pick yellow",
    "pick up the green block", "pick up the red block",
    "place green", "place red", "place yellow",
    "place the green block right", "place the red block left",
    "place the yellow block forward", "place the yellow block right",
    "put it on the back", "put it on the forward",
    "reset the scene",
    "stack blue and green", "stack blue green and red",
    "stack blue green and yellow", "stack green and yellow",
    "stack green red", "stack red yellow",
    "stack yellow and blue", "stack yellow blue",
    "stack yellow blue and green", "stack yellow red and blue",
    "take the blue one", "take the green one",
    "take the red one", "take the yellow one",
)


class _BigramLM:
    """Additive-smoothed bigram model over demo vocab + sentence boundaries.

    Provides log P(word | prev) for reranking edit-distance candidates.
    """

    BOS = "<s>"
    EOS = "</s>"
    SMOOTHING_K = 0.5

    def __init__(self, vocab: tuple[str, ...]) -> None:
        self._vocab_set: frozenset[str] = frozenset(vocab) | {self.BOS, self.EOS}
        self._v: int = len(self._vocab_set)
        self._uni: Counter[str] = Counter()
        self._bi: dict[str, Counter[str]] = defaultdict(Counter)

    def fit(self, sentences: tuple[str, ...]) -> _BigramLM:
        for sent in sentences:
            toks = [self.BOS] + [w for w in sent.lower().split()
                                 if w in self._vocab_set] + [self.EOS]
            for a, b in zip(toks[:-1], toks[1:], strict=True):
                self._uni[a] += 1
                self._bi[a][b] += 1
            self._uni[toks[-1]] += 1
        return self

    def log_p_cond(self, word: str, prev: str) -> float:
        if word not in self._vocab_set:
            word = self.EOS
        if prev not in self._vocab_set:
            prev = self.BOS
        numer = self._bi[prev][word] + self.SMOOTHING_K
        denom = self._uni[prev] + self.SMOOTHING_K * self._v
        return math.log(numer / denom)


_LM: _BigramLM | None = None


def _get_lm() -> _BigramLM:
    """Lazily build the bigram LM on first use (avoids module-import cost)."""
    global _LM
    if _LM is None:
        _LM = _BigramLM(_VOCAB).fit(_DEMO_TEMPLATES)
    return _LM


def fuzzy_snap(text: str, cutoff: float = 0.5) -> str:
    """Post-process a noisy voice transcript into something the parser likes.

    Pipeline (vocab-first dispatch with bigram LM rerank — the B7 method
    from the voice-correction research, which reaches phys_acc=0.733 on
    Newton physics validation vs the previous B3-style production at 0.633):

      1. Lowercase + strip punctuation.
      2. Drop pure disfluencies (um / uh / like / …).
      3. For each token:
         a. If in vocab, pass through. This trusts the ASR's already-correct
            tokens — and fixes a real bug in the prior dispatch where
            "drive left" became "drive pick" because the phonetic table
            mapped "left" → "pick" before the vocab check ran.
         b. If in the hand phonetic table, use that mapping (handles known
            mishears: peter→pick, ride→red, flower→tower, …).
         c. Else: difflib top-5 close matches against vocab, then rerank by
            bigram LM score against the previous chosen token. Picks the
            candidate that best fits the sentence context.
      4. Always emits the closest vocab match for OOV tokens — never
         rejects, because the demo target is non-native speakers whose
         pronunciation rarely yields exact ASR hits.
    """
    clean = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE).lower()
    lm = _get_lm()
    out: list[str] = []
    prev = _BigramLM.BOS

    for word in clean.split():
        if word in _FILLERS:
            continue
        if word in _VOCAB:
            chosen = word
        elif word in _PHONETIC_MAP:
            chosen = _PHONETIC_MAP[word]
        else:
            # Aggressive matching: every OOV token gets snapped to its
            # closest vocab member. The demo target is non-native speakers
            # whose pronunciation rarely yields exact ASR hits, so we'd
            # rather over-correct a stray "one"→"on" (parser ignores
            # short noise words anyway) than under-correct a mispronounced
            # action verb. Newton physics validation: the unguarded
            # version reaches phys_acc=0.733 vs guarded 0.700.
            candidates = difflib.get_close_matches(word, _VOCAB, n=5, cutoff=cutoff)
            if not candidates:
                chosen = word
            elif len(candidates) == 1:
                chosen = candidates[0]
            else:
                best_score = -math.inf
                chosen = candidates[0]
                for cand in candidates:
                    ratio = difflib.SequenceMatcher(None, word, cand).ratio()
                    score = ratio + lm.log_p_cond(cand, prev)
                    if score > best_score:
                        best_score = score
                        chosen = cand
        out.append(chosen)
        prev = chosen
    return " ".join(out)
