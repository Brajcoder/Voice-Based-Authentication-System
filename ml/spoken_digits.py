"""Offline recognition of English digit sequences in 16 kHz mono recordings."""

from threading import local

import numpy as np

DIGITS = "zero one two three four five six seven eight nine".split()
_GRAMMAR_DIGITS = DIGITS + ["oh"]
_decoders = local()


def recognize_digits(signal):
    from pocketsphinx import Decoder

    if not hasattr(_decoders, "digits"):
        decoder = Decoder(lm=None, samprate=16000, loglevel="FATAL")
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
