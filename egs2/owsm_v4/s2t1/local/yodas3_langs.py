"""Language codes and LID routing for cleaning YODAS v3.

The LID filter keeps an utterance only if every prediction matches the
language it is labelled with, so a language a LID model cannot output would
lose all of its data. Each language is therefore checked by models that can
output it:

    speech  SpeechBrain VoxLingua107 ECAPA (as for YODAS2 in OWSM v4) if it
            has the language, else MMS-LID-4017, else OWSM v4's own LID
    text    fastText lid.176 (as for YODAS2) if it has the language, else
            GlotLID

Predictions are compared as ISO 639-3 codes, accepting the macrolanguage and
its individual languages as one (e.g. orm and gaz).
"""

import re
from typing import Iterable, Set

from iso639 import languages as iso_languages
from utils import TO_ISO_LANGUAGE_CODE

# Macrolanguages and the individual languages that LID models output for them
_GROUPS = [
    {"ara", "arb"},
    {"aym", "ayr"},
    {"aze", "azj", "azb"},
    {"cre", "crk", "crj", "crl", "crm", "csw", "cwd"},
    {"est", "ekk"},
    {"fas", "pes"},
    {"fil", "tgl"},
    {"grn", "gug"},
    {"kur", "kmr", "ckb"},
    {"lav", "lvs"},
    {"mon", "khk"},
    {"msa", "zsm"},
    {"nep", "npi"},
    {"nor", "nob", "nno"},
    {"ori", "ory"},
    {"orm", "gaz"},
    {"pus", "pbt"},
    {"sqi", "als"},
    {"swa", "swh"},
    {"uzb", "uzn"},
    {"zho", "cmn"},
]
EQUIVALENT = {code: group for group in _GROUPS for code in group}

# Languages lid.176 has a label for but almost never predicts on YODAS
# subtitles: Cantonese comes out as zh (3.6% match vs 64% for GlotLID),
# Sardinian as other Romance languages (0% vs 89%)
TEXT_LID_OVERRIDE = {"yue": "glotlid", "srd": "glotlid"}


# On 150 YODAS v3 Zulu clips whose subtitles GlotLID labels Zulu, OWSM v4
# predicted zul for 48% and MMS-LID-4017 for 33% (Cantonese: 35% and 98%)
SPEECH_LID_OVERRIDE = {"zul": "owsm"}


# Labels with no OWSM token of their own. Written Norwegian on YouTube is
# overwhelmingly Bokmål; Kurdish is split by script in owsm_token().
OWSM_TOKEN = {"nor": "nob"}
_ARABIC_SCRIPT = re.compile("[\u0600-\u06ff]")
_LETTER = re.compile(r"[^\W\d_]")


def owsm_tokens(iso3: str) -> Set[str]:
    """Every OWSM language token a recording labelled ``iso3`` can get."""
    if iso3 == "kur":
        return {"kmr", "ckb"}
    return {OWSM_TOKEN.get(iso3, iso3)}


def owsm_token(iso3: str, text: str) -> str:
    """The OWSM language token of a recording labelled ``iso3``.

    Kurdish is labelled kur in YODAS, but OWSM has a token for each of its
    written standards: Sorani (ckb) in Arabic script, Kurmanji (kmr) in Latin.
    """
    if iso3 == "kur":
        arabic = len(_ARABIC_SCRIPT.findall(text))
        return "ckb" if 2 * arabic > len(_LETTER.findall(text)) else "kmr"
    return OWSM_TOKEN.get(iso3, iso3)


def to_iso3(code: str) -> str:
    """ISO 639-3 code for a label of any of the LID models or YODAS.

    Unknown codes are returned unchanged, so they never match a label.
    """
    code = code.removeprefix("__label__").split("_")[0].split(":")[0].strip("<> ")
    if code in TO_ISO_LANGUAGE_CODE:
        return TO_ISO_LANGUAGE_CODE[code]
    try:
        if len(code) == 2:
            return iso_languages.get(alpha2=code).part3
        if len(code) == 3:
            return iso_languages.get(part3=code).part3
    except KeyError:
        pass
    return code


def accepted(iso3: str) -> Set[str]:
    """The predictions that count as a match for language ``iso3``."""
    return EQUIVALENT.get(iso3, {iso3})


def covers(iso3: str, labels: Iterable[str]) -> bool:
    """Whether a model with these labels can output language ``iso3``."""
    return bool(accepted(iso3) & {to_iso3(label) for label in labels})


def route(iso3: str, speechbrain_labels, mms_labels, lid176_labels) -> dict:
    """Which models check language ``iso3``."""
    speech = SPEECH_LID_OVERRIDE.get(iso3)
    if speech is None:
        if covers(iso3, speechbrain_labels):
            speech = "speechbrain"
        elif covers(iso3, mms_labels):
            speech = "mms"
        else:
            speech = "owsm"
    text = TEXT_LID_OVERRIDE.get(iso3)
    if text is None:
        text = "lid176" if covers(iso3, lid176_labels) else "glotlid"
    return {"speech": speech, "text": text}
