"""Speech-recognition noise: what the recognizer *heard* when the caller *said* something.

Caller utterances are built from segments (plain text, an account number, an amount, a spelled
account number). Each segment type gets its own kind of error, like a phone-line recognizer:
letters that sound alike are confused (B/P/D/T, M/N, F/S), digits are dropped, and words go missing
(never the few that carry the meaning: yes, no, not...). Spelled-out letters ("B as in Bravo") and
names are heard correctly.

Everything is deterministic: the same scenario seed gives the same errors.
"""

from __future__ import annotations

import hashlib
import random
import re

# Letters a phone-line recognizer confuses: each letter and what it may be heard as.
CONFUSIONS: dict[str, str] = {
    "B": "PDT",
    "P": "BT",
    "D": "BT",
    "T": "DP",
    "M": "N",
    "N": "M",
    "F": "S",
    "S": "F",
}

NATO = {
    "B": "Bravo", "C": "Charlie", "D": "Delta", "F": "Foxtrot", "G": "Golf", "H": "Hotel", "J": "Juliet",
    "K": "Kilo", "L": "Lima", "M": "Mike", "N": "November", "P": "Papa", "R": "Romeo", "S": "Sierra",
    "T": "Tango", "V": "Victor", "W": "Whiskey", "X": "X-ray", "Z": "Zulu",
}  # fmt: skip

# Every spelling-alphabet word an agent might use, to the letter it stands for (callers use NATO above).
SPELLING_WORDS = {
    **{w.lower(): c for c, w in NATO.items()},
    "alpha": "A", "alfa": "A", "echo": "E", "india": "I", "oscar": "O", "quebec": "Q", "uniform": "U",
    "yankee": "Y", "juliett": "J", "xray": "X",
}  # fmt: skip

ID_RE = re.compile(r"^[A-Z]{2}\d{4}$")

# Words the recognizer never drops (they carry the meaning of the turn).
_KEEP = re.compile(
    r"\d|\$|^[A-Z]$|card|transfer|password|appointment|account|code|phone|yes|no|not|don't|can't",
    re.IGNORECASE,
)

# The key words of any wording, also never dropped from the words of a wording other than the default
# (see bankdesk.wording): yes, no and corrections in their usual forms, negations ("haven't"), and digits
# and letters spelled out. _KEEP covers the default wording's own key words; this gives another wording's
# the same protection, so a caller who says "yep" or "nope" is heard as well as one who says "yes" or
# "no". The default wording keeps _KEEP alone, so its calls (and the logged calls) do not change; its own
# "right", "sorry" and "haven't" can still drop (sparing them too would change 36 of the 2,000 logged calls).
SPARED_WORDS = frozenset({
    "yes", "yeah", "yep", "yup", "ya", "uh-huh", "mm-hmm", "mhm", "correct", "right", "exactly",
    "absolutely", "sure", "okay", "ok", "alright", "no", "nope", "nah", "not", "never", "wrong",
    "incorrect", "actually", "sorry", "wait",
    "zero", "oh", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    *SPELLING_WORDS,
})  # fmt: skip
SPARED_PHRASES = (("that's", "it"),)


def _spared(words: list[str]) -> list[bool]:
    """Which of these words are key words of any wording (see :data:`SPARED_WORDS`)."""
    bare = [re.sub(r"^\W+|\W+$", "", w.lower().replace("\u2019", "'")) for w in words]
    out = [b in SPARED_WORDS or b.endswith("n't") for b in bare]
    for phrase in SPARED_PHRASES:
        n = len(phrase)
        for i in range(len(bare) - n + 1):
            if tuple(bare[i : i + n]) == phrase:
                out[i : i + n] = [True] * n
    return out


def rng_for(*parts: object) -> random.Random:
    """A random generator seeded from any parts (stable across runs and machines)."""
    h = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return random.Random(int.from_bytes(h[:8], "big"))


def trial_seed(seed: int, trial: int = 0) -> int:
    """The noise seed for one trial of a scenario.

    Trial 0 is the scenario's own seed: the logged calls and the test sets were made with it. Trials 1,
    2, ... are the same caller on another line: fresh recognition errors, the same for every run of that
    trial. The caller keeps the scenario's seed for the first hearing of each number on every trial,
    since the scenario's look-alike accounts are planted where that first hearing lands.
    """
    if trial < 0:
        raise ValueError(f"trial must be 0 or more, not {trial}")
    if trial == 0:
        return seed
    h = hashlib.sha256(f"trial|{seed}|{trial}".encode()).digest()
    return int.from_bytes(h[:6], "big")


def levels(level: float) -> tuple[float, float, float]:
    """(letter confusion, digit drop, word drop) probabilities for a noise level in [0, 1]."""
    return 0.75 * level, 0.25 * level, 0.10 * level


def spoken_id(account_id: str) -> str:
    """How a caller reads an account number: 'B N 4 8 2 1'."""
    return " ".join(account_id)


def spelled_id(account_id: str) -> str:
    """How a caller spells an account number when corrected: 'B as in Bravo, N as in November, 4 8 2 1'."""
    letters = [f"{c} as in {NATO.get(c, c)}" for c in account_id if c.isalpha()]
    digits = " ".join(c for c in account_id if c.isdigit())
    return ", ".join(letters) + ", " + digits


def hear_id(account_id: str, level: float, seed: int, key: str, k: int) -> str:
    """The account number as heard the ``k``-th time it is said (no spaces, e.g. 'PN4821' or 'BN421').

    The draw depends only on (seed, key, k), so scenario generation can predict the first mishearing
    and put a look-alike account in the database.
    """
    p_letter, p_digit, _ = levels(level)
    r = rng_for(seed, key, account_id, k)
    out = []
    dropped = False
    for c in account_id:
        if c.isalpha() and c in CONFUSIONS and r.random() < p_letter:
            out.append(r.choice(CONFUSIONS[c]))
        elif c.isdigit() and not dropped and r.random() < p_digit / 2:
            dropped = True  # at most one digit cut off per reading
        else:
            out.append(c)
    return "".join(out)


def could_hear_id(account_id: str, heard: str) -> bool:
    """Can the recognizer turn ``account_id`` into ``heard``? Letters it confuses (see :data:`CONFUSIONS`)
    and at most one dropped digit, as in :func:`hear_id`."""
    if heard == account_id:
        return True
    letters, digits = account_id[:2], account_id[2:]
    if len(heard) not in (len(account_id), len(account_id) - 1) or len(heard) < 2:
        return False
    if any(h != t and h not in CONFUSIONS.get(t, "") for t, h in zip(letters, heard[:2], strict=True)):
        return False
    rest = heard[2:]
    return rest == digits or any(digits[:i] + digits[i + 1 :] == rest for i in range(len(digits)))


def could_hear_amount(amount: int, heard: int) -> bool:
    """Can the recognizer turn ``amount`` into ``heard``? Itself, or without its last digit (see
    :func:`hear_amount`)."""
    return heard == amount or (amount >= 100 and heard == amount // 10)


def hear_amount(amount: int, level: float, seed: int, k: int) -> int:
    """An amount as heard: on noisy lines the last digit is sometimes cut off (750 -> 75)."""
    r = rng_for(seed, "amount", k)
    if amount >= 100 and r.random() < 0.35 * level:
        return amount // 10
    return amount


def heard_words(
    text: str, level: float, seed: int, k: int, spare: bool = False, keep: tuple[int, ...] = ()
) -> list[bool]:
    """Which words of plain text the recognizer hears (see :func:`hear_text`), one flag per word."""
    words = text.split(" ")
    _, _, p_word = levels(level)
    if p_word <= 0:
        return [True] * len(words)
    r = rng_for(seed, "words", k)
    spared = _spared(words) if spare else [False] * len(words)
    for i in keep:
        spared[i] = True
    kept = [bool(_KEEP.search(w) or r.random() >= p_word or s) for w, s in zip(words, spared, strict=True)]
    return kept if any(kept) else [True] * len(words)


def is_key_word(word: str) -> bool:
    """A word whose loss could change what a caller said: yes, no, a correction, a negation, a spelled-out
    digit or letter (see :data:`SPARED_WORDS`), or one the recognizer never drops in any wording."""
    return bool(_KEEP.search(word)) or _spared([word])[0]


def hear_text(
    text: str, level: float, seed: int, k: int, spare: bool = False, keep: tuple[int, ...] = ()
) -> str:
    """Drop some filler words from plain text. ``spare=True`` (the words of a wording other than the
    default) also keeps every word in :data:`SPARED_WORDS`, and ``keep`` lists words (by position) never to
    drop, such as the words of a detail; the random draws are the same either way."""
    kept = heard_words(text, level, seed, k, spare, keep)
    return " ".join(w for w, ok in zip(text.split(" "), kept, strict=True) if ok)


def normalize_id(raw: str) -> str:
    """Account number as a tool would read it: letters and digits only, upper case."""
    return re.sub(r"[^A-Za-z0-9]", "", str(raw or "")).upper()
