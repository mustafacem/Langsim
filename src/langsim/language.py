"""The public language boundary: syllabary, word morphology, and change.

Words are not atoms here. A word is a concatenation of one to three syllables
drawn from a closed syllabary, so forms have internal structure that can be
reused as morphology (a shared syllable across related meanings) and eroded by
sound change. An utterance is a sequence of such words.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from random import Random
from typing import Iterable, Sequence


ONSETS = (
    "b", "d", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z",
    "kr", "tr", "vl", "zn", "sk", "br", "dr",
)
NUCLEI = ("a", "e", "i", "o", "u")
CODAS = ("", "f", "k", "l", "m", "n", "r", "s", "v", "z")

SYLLABARY_SIZE = 64

# A closed syllabary keeps the channel checkable while leaving a combinatorial
# space of words far larger than any run will use.
def _build_syllabary(size: int = SYLLABARY_SIZE) -> tuple[str, ...]:
    """Deterministically select a spread-out subset of possible syllables."""
    every = [
        onset + nucleus + coda
        for onset, nucleus, coda in product(ONSETS, NUCLEI, CODAS)
    ]
    # A fixed stride samples across the whole space instead of taking a
    # single onset's block, and stays identical between runs.
    stride = max(1, len(every) // size)
    selected: list[str] = []
    seen: set[str] = set()
    for index in range(0, len(every), stride):
        syllable = every[index]
        if syllable not in seen:
            seen.add(syllable)
            selected.append(syllable)
        if len(selected) == size:
            break
    return tuple(selected)


DEFAULT_SYLLABARY = _build_syllabary()

# A syllabary this permissive can in principle spell a short English word.
# Public data must never contain one, so known words are rejected outright.
ENGLISH_BLOCKLIST = frozenset(
    """
    a an and are as at be but by can do for from get go had has have he her
    him his how i if in is it its me my no not of on or our out see she so
    some that the their them then there these they this to up us was we were
    what when where which who will with you your all any been come could did
    does down first give great just know like look make man many more most
    much must new now old one only other over own said same see should since
    such take than time two very want way well who why work would year
    bad bag ban bar bas bat bed beg bel ben bet bid big bin bit bob bog bon
    bor bos bot bud bug bum bun bur bus but dam dan dar den did dig dim din
    dip dog dol don dor dos dot dug dun gal gam gan gap gas gel gem gen get
    gim gin gob god gon got gum gun gut kid kin kit lab lad lag lam lap las
    lat led leg len les let lid lim lip lit lob log lon lor los lot lug man
    map mar mas mat men mes met mid mil mob mod mom mon mop mos mud mug mum
    nab nag nap net nil nip nod nor nos not nun nut pad pal pan par pas pat
    peg pen pes pet pig pin pit pod pon pop por pos pot pub pug pun pup put
    ram ran rap rat red ref rem res ret rib rid rig rim rip rob rod rot rub
    rug rum run rut sad sag sal sam san sap sat set sin sip sir sis sit sob
    sod son sos sot sub sum sun tab tag tal tam tan tap tar tas tat ten tin
    tip tom ton top tor tos tot tub tug tum van vas vat vet vim tom
    """.split()
)

MIN_SYLLABLES_PER_WORD = 1
MAX_SYLLABLES_PER_WORD = 3
MIN_WORDS = 1
MAX_WORDS = 6


@dataclass(frozen=True)
class ValidationResult:
    accepted: bool
    utterance: str | None
    reason: str | None = None


class LanguageValidator:
    """Accepts only utterances built from the closed syllabary."""

    def __init__(
        self,
        syllables: Iterable[str] = DEFAULT_SYLLABARY,
        min_words: int = MIN_WORDS,
        max_words: int = MAX_WORDS,
        max_syllables_per_word: int = MAX_SYLLABLES_PER_WORD,
    ) -> None:
        self.syllables = tuple(dict.fromkeys(syllables))
        self.syllable_set = frozenset(self.syllables)
        self.min_words = min_words
        self.max_words = max_words
        self.max_syllables_per_word = max_syllables_per_word
        if not self.syllables:
            raise ValueError("The syllabary cannot be empty")
        self._longest = max(len(item) for item in self.syllables)

    # -- validation --------------------------------------------------------

    def segment(self, word: str) -> tuple[str, ...] | None:
        """Return the syllables spelling `word`, or None if it cannot be.

        Prefers the segmentation with the fewest syllables so that a word's
        morphology is read the way a speaker most likely built it.
        """
        length = len(word)
        if not length:
            return None
        # best[i] = fewest-syllable segmentation of word[:i]
        best: list[tuple[str, ...] | None] = [()] + [None] * length
        for end in range(1, length + 1):
            for size in range(1, min(self._longest, end) + 1):
                start = end - size
                prefix = best[start]
                if prefix is None:
                    continue
                piece = word[start:end]
                if piece not in self.syllable_set:
                    continue
                candidate = prefix + (piece,)
                current = best[end]
                if current is None or len(candidate) < len(current):
                    best[end] = candidate
        result = best[length]
        if result is None or len(result) > self.max_syllables_per_word:
            return None
        return result

    def validate(self, candidate: object) -> ValidationResult:
        if not isinstance(candidate, str):
            return ValidationResult(False, None, "not_a_string")
        normalized = " ".join(candidate.lower().strip().split())
        if not normalized:
            return ValidationResult(False, None, "empty")
        words = normalized.split(" ")
        if not self.min_words <= len(words) <= self.max_words:
            return ValidationResult(False, None, "wrong_length")
        for word in words:
            if not word.isalpha():
                # Rejects punctuation, digits, and model prose artifacts.
                return ValidationResult(False, None, "not_alphabetic")
            if word in ENGLISH_BLOCKLIST:
                return ValidationResult(False, None, "english_word")
            if self.segment(word) is None:
                return ValidationResult(False, None, "unspellable")
        return ValidationResult(True, normalized)

    # -- description for prompts ------------------------------------------

    def sample_syllables(self, rng: Random, count: int = 28) -> list[str]:
        """A shuffled subset for prompting.

        Showing the whole syllabary in a fixed order taught earlier models to
        echo its prefix; a shuffled sample also keeps the prompt small.
        """
        pool = list(self.syllables)
        rng.shuffle(pool)
        return pool[:count]

    def coin(self, rng: Random, syllables: int | None = None) -> str:
        """Invent one well-formed word (used for mutation and seeding)."""
        count = syllables or rng.randint(1, self.max_syllables_per_word)
        for _ in range(50):
            word = "".join(rng.choice(self.syllables) for _ in range(count))
            if word not in ENGLISH_BLOCKLIST and self.segment(word) is not None:
                return word
        return self.syllables[0]

    # -- change ------------------------------------------------------------

    def mutate(self, utterance: str, rng: Random) -> str:
        """Apply one small transmission change, staying well-formed.

        Changes act at both levels: whole words (insert, drop, reorder) and
        syllables inside a word (substitute, drop, fuse), which is what lets
        forms erode and re-form rather than merely being swapped.
        """
        result = self.validate(utterance)
        if not result.accepted or result.utterance is None:
            raise ValueError("Only a valid utterance can mutate")
        words = result.utterance.split()
        operations = (
            "syllable_substitute",
            "syllable_drop",
            "syllable_add",
            "word_swap",
            "word_drop",
            "word_add",
        )
        weights = (0.3, 0.2, 0.15, 0.15, 0.1, 0.1)
        for _ in range(8):
            operation = rng.choices(operations, weights=weights, k=1)[0]
            changed = self._apply(operation, list(words), rng)
            if changed is None:
                continue
            candidate = " ".join(changed)
            if self.validate(candidate).accepted and candidate != result.utterance:
                return candidate
        return result.utterance

    def _apply(
        self, operation: str, words: list[str], rng: Random
    ) -> list[str] | None:
        if operation.startswith("syllable"):
            index = rng.randrange(len(words))
            parts = list(self.segment(words[index]) or ())
            if not parts:
                return None
            if operation == "syllable_substitute":
                parts[rng.randrange(len(parts))] = rng.choice(self.syllables)
            elif operation == "syllable_drop":
                if len(parts) <= 1:
                    return None
                del parts[rng.randrange(len(parts))]
            else:  # syllable_add
                if len(parts) >= self.max_syllables_per_word:
                    return None
                parts.insert(rng.randrange(len(parts) + 1), rng.choice(self.syllables))
            words[index] = "".join(parts)
            return words
        if operation == "word_swap":
            if len(words) < 2:
                return None
            index = rng.randrange(len(words) - 1)
            words[index], words[index + 1] = words[index + 1], words[index]
            return words
        if operation == "word_drop":
            if len(words) <= self.min_words:
                return None
            del words[rng.randrange(len(words))]
            return words
        if len(words) >= self.max_words:
            return None
        words.insert(rng.randrange(len(words) + 1), self.coin(rng))
        return words


def syllable_profile(utterance: str, validator: LanguageValidator) -> list[str]:
    """Every syllable used in an utterance, for morphology analysis."""
    profile: list[str] = []
    for word in utterance.split():
        profile.extend(validator.segment(word) or ())
    return profile


def word_complexity(utterance: str, validator: LanguageValidator) -> float:
    """Mean syllables per word — the run's headline complexity measure."""
    words: Sequence[str] = utterance.split()
    if not words:
        return 0.0
    counts = [len(validator.segment(word) or ()) for word in words]
    return sum(counts) / len(counts)
