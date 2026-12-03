"""Offline recognition of English digit sequences in 16 kHz mono recordings."""

from threading import local

import numpy as np

DIGITS = "zero one two three four five six seven eight nine".split()
_GRAMMAR_DIGITS = DIGITS + ["oh"]
_decoders = local()


def recognize_digits(signal):
    from pocketsphinx import Decoder

    if not hasattr(_decoders, "digits"):
        decoder = Decoder(lm=None, samprate=16000, remove_dc=True, loglevel="FATAL")
        grammar = (
            "#JSGF V1.0; grammar digits; "
            "<digit> = " + " | ".join(_GRAMMAR_DIGITS) + "; "
            "public <sequence> = <digit> <digit> <digit> <digit> <digit> <digit>;"
        )
        decoder.add_jsgf_string("digits", grammar)
        decoder.activate_search("digits")
        _decoders.digits = decoder
    decoder = _decoders.digits
    pcm = (np.clip(signal, -1, 1) * 32767).astype("<i2").tobytes()
    decoder.start_utt()
    try:
        decoder.process_raw(pcm, False, True)
    finally:
        decoder.end_utt()
    hypothesis = decoder.hyp()
    if not hypothesis or not hypothesis.hypstr:
        return ""
    words = ["zero" if w == "oh" else w for w in hypothesis.hypstr.lower().split()]
    return " ".join(words)


def _word_edit_distance(a: list[str], b: list[str]) -> int:
    """Compute Levenshtein edit distance between two word sequences."""
    if len(a) < len(b):
        return _word_edit_distance(b, a)
    prev = list(range(len(b) + 1))
    for i, wa in enumerate(a, start=1):
        curr = [i]
        for j, wb in enumerate(b, start=1):
            cost = 0 if wa == wb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def challenge_matches(spoken: str, expected: str, max_edits: int = 1) -> tuple[bool, str]:
    """
    Normalize spoken ASR output and check whether it matches the expected
    6-digit challenge within at most `max_edits` word-level edits.
    Returns (is_match, normalized_spoken).
    """
    spoken_words = ["zero" if w == "oh" else w for w in spoken.lower().split()]
    expected_words = expected.lower().split()
    normalized_spoken = " ".join(spoken_words)
    if not expected_words or not spoken_words:
        return False, normalized_spoken
    distance = _word_edit_distance(spoken_words, expected_words)
    return distance <= max_edits and len(spoken_words) >= len(expected_words) - max_edits, normalized_spoken
