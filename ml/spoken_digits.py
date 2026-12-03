"""Offline recognition of English digit sequences in 16 kHz mono recordings."""

import re
from threading import Lock, local

import numpy as np

DIGITS = "zero one two three four five six seven eight nine".split()
_DIGIT_SET = set(DIGITS)
_NUM_TO_WORD = {str(i): w for i, w in enumerate(DIGITS)}
_HOMOPHONES = {
    "oh": "zero",
    "o": "zero",
    "won": "one",
    "to": "two",
    "too": "two",
    "tree": "three",
    "for": "four",
    "ate": "eight",
}
_GRAMMAR_DIGITS = DIGITS + ["oh"]

_decoders = local()
_whisper_model = None
_whisper_lock = Lock()


def _get_whisper_model():
    global _whisper_model
    if _whisper_model is None:
        with _whisper_lock:
            if _whisper_model is None:
                from faster_whisper import WhisperModel

                _whisper_model = WhisperModel("tiny.en", device="cpu", compute_type="int8")
    return _whisper_model


def normalize_digit_text(text: str) -> list[str]:
    """Convert raw ASR text (words, digits like '129858', punctuation, homophones) to digit words."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())
    words: list[str] = []
    for tok in cleaned.split():
        if tok.isdigit():
            for ch in tok:
                words.append(_NUM_TO_WORD[ch])
        else:
            mapped = _HOMOPHONES.get(tok, tok)
            if mapped in _DIGIT_SET:
                words.append(mapped)
    return words


def _recognize_pocketsphinx(signal: np.ndarray) -> str:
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
    return " ".join(normalize_digit_text(hypothesis.hypstr))


def recognize_digits(signal) -> str:
    """
    Recognize spoken English digits from a 16 kHz mono float32 signal.
    Uses faster-whisper (tiny.en) for accent-robust recognition, falling back
    to PocketSphinx JSGF if Whisper weights are unavailable.
    """
    audio = np.asarray(signal, dtype=np.float32)
    try:
        model = _get_whisper_model()
        segments, _ = model.transcribe(
            audio,
            language="en",
            beam_size=2,
            vad_filter=False,
            initial_prompt="zero one two three four five six seven eight nine",
        )
        raw_text = " ".join(seg.text for seg in segments)
        return " ".join(normalize_digit_text(raw_text))
    except Exception:
        return _recognize_pocketsphinx(audio)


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
    spoken_words = normalize_digit_text(spoken)
    expected_words = expected.lower().split()
    normalized_spoken = " ".join(spoken_words)
    if not expected_words or not spoken_words:
        return False, normalized_spoken
    distance = _word_edit_distance(spoken_words, expected_words)
    return distance <= max_edits and len(spoken_words) >= len(expected_words) - max_edits, normalized_spoken
