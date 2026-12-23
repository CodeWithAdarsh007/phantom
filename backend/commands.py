"""Constrained voice/typed commands -> validated mixer actions.

Deterministic parsing is enough for a handful of verbs; no language model is involved, and only
the actions in ACTIONS can ever be produced. Transcribed text (from push-to-talk) goes through the
same parser. Hindi/Hinglish number words are accepted for speaker numbers.
"""
from __future__ import annotations

import re

ACTIONS = {"solo", "mute", "unmute", "restore_all", "original", "processed", "noise_on", "noise_off",
           "export", "stop", "volume"}

NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "first": 1, "second": 2, "third": 3,
    "ek": 1, "do": 2, "teen": 3, "char": 4, "chaar": 4, "paanch": 5, "won": 1, "to": 2, "too": 2, "tree": 3,
    "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "01": 1, "02": 2, "03": 3,
}


def _speaker(text: str) -> int | None:
    m = re.search(r"(?:speaker|person|channel|number|no\.?)\s*([a-z0-9]+)", text)
    if m and m.group(1) in NUMBER_WORDS:
        return NUMBER_WORDS[m.group(1)]
    m = re.search(r"\b([a-z0-9]+)\s*(?:speaker|person|wala|wale|waala)\b", text)
    if m and m.group(1) in NUMBER_WORDS:
        return NUMBER_WORDS[m.group(1)]
    return None


def parse_command(text: str, n_speakers: int = 3) -> dict:
    t = " " + re.sub(r"[^a-z0-9. ]+", " ", text.lower()) + " "
    t = re.sub(r"\s+", " ", t)
    spk = _speaker(t)

    def out(action, **kw):
        if spk is not None and not (1 <= spk <= n_speakers) and action in ("solo", "mute", "unmute", "export", "volume"):
            return {"ok": False, "text": text, "error": f"There is no speaker {spk} (session has {n_speakers})."}
        assert action in ACTIONS
        return {"ok": True, "text": text, "action": action, **kw}

    if re.search(r"\b(restore|reset|unmute) (all|everyone|everybody)|sab(ko)? (wapas|on)|restore all", t):
        return out("restore_all")
    if re.search(r"\b(original|raw|unprocessed|bypass)\b", t):
        return out("original")
    if re.search(r"\b(processed|phantom|separated)\b", t):
        return out("processed")
    if re.search(r"\b(reduce|remove|cut|lower)\b.*\b(noise|background)\b|noise (on|kam)", t):
        return out("noise_on")
    if re.search(r"\b(noise|enhancement) off\b", t):
        return out("noise_off")
    if re.search(r"\bstop\b.*\b(recording|record)\b|\bstop\b", t):
        return out("stop")
    if re.search(r"\b(volume|gain)\b", t) and spk is not None:
        m = re.search(r"(\d{1,3})\s*(?:percent|%)", t)
        if m:
            return out("volume", speaker=spk, gain=min(200, int(m.group(1))) / 100)
    if spk is not None:
        if re.search(r"\b(solo|only|isolate|listen to|sirf|focus)\b", t):
            return out("solo", speaker=spk)
        if re.search(r"\b(unmute)\b", t):
            return out("unmute", speaker=spk)
        if re.search(r"\b(mute|silence|band|chup)\b", t):
            return out("mute", speaker=spk)
        if re.search(r"\b(export|save|download)\b", t):
            return out("export", speaker=spk)
    return {"ok": False, "text": text, "error": "Not a supported command. Try: 'solo speaker one', 'mute speaker two', "
            "'restore all speakers', 'switch to original audio', 'reduce background noise', 'export speaker three'."}
