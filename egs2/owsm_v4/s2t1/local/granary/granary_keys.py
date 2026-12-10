#!/usr/bin/env python3
"""Turn a Granary v2 ``audio_filepath`` back into a path in a corpus we hold.

Granary ships manifests only. Every record names its audio as
``data_<lang>_<corpus>_<the source path with "/" replaced by "_">``, so the
join is a parse, not a lookup. The prefix between ``<corpus>`` and the source
path is NVIDIA's own staging directory and differs per language even inside one
corpus (``mt`` has ``..._voxpopuli_mt_audios_``, ``de`` has ``..._voxpopuli_de_``,
``lt`` has ``..._voxpopuli_processed_audios_``), so these parsers anchor on the
*tail* of the name and ignore everything before it.
"""
from __future__ import annotations

import re

#: VoxPopuli unlabelled: ``<event>_<lang>_<segment_no>.flac``. The event id
#: starts ``YYYYMMDD-HHMM-`` and may itself contain "_"
#: (``20130218-1406-SPECIAL-20130218-1406-SPECIAL-CONFERENCE_OF_PRESIDENTS``),
#: so the body is greedy and only the ``_<lang>_<n>.flac`` tail is fixed.
VOXPOPULI = re.compile(r"(?P<event>\d{8}-\d{4}-.+)_(?P<lang>[a-z]{2})_(?P<seg>\d+)\.flac$")

#: VoxPopuli transcribed ("improved"): ``<session>-<lang>_<date>-<time>_<idx>.wav``.
#: The time separator is ":" in every leaf but Polish, which uses "-"; on disk it
#: is always ":", so the parser accepts either and returns the colon form.
VOXPOPULI_IMPROVED = re.compile(
    r"(?P<sess>\d{8}-\d{4}-[A-Za-z0-9-]+-(?P<lang>[a-z]{2}))_(?P<date>\d{8})-"
    r"(?P<h>\d{2})[:-](?P<m>\d{2})[:-](?P<s>\d{2})_(?P<idx>\d+)\.wav$"
)

#: LibriLight: the staging path is ``libri_light/unlab_60k_seg/large/<spk>/<book>/<file>/<seg>.flac``.
LIBRILIGHT = re.compile(
    r"libri_light_unlab_60k_seg_(?P<split>large|medium|small)_(?P<spk>\d+)_(?P<book>\d+)_"
    r"(?P<file>.+?)_(?P<seg>\d{4})(?:_(?P<part>p\d+))?\.flac$"
)


def voxpopuli_key(audio_filepath):
    """-> (event_id, segment_no, year) as they appear in ``unlabelled_v2.tsv``."""
    m = VOXPOPULI.search(audio_filepath)
    if not m:
        return None
    event = m.group("event")
    return f"{event}_{m.group('lang')}", m.group("seg"), event[:4]


def voxpopuli_improved_key(audio_filepath):
    """-> (stem, year) of the pre-cut file under ``_transcribed_data/<lang>/<year>/``."""
    m = VOXPOPULI_IMPROVED.search(audio_filepath)
    if not m:
        return None
    stem = (f"{m.group('sess')}_{m.group('date')}-"
            f"{m.group('h')}:{m.group('m')}:{m.group('s')}_{m.group('idx')}")
    return stem, stem[:4]


def librilight_key(audio_filepath):
    """-> (split, speaker, book_id, source file stem, segment index).

    The segment index is an offset into Libri-Light's own VAD segmentation of
    the source file; nothing in the manifest gives its start time.
    """
    m = LIBRILIGHT.search(audio_filepath)
    if not m:
        return None
    return m.group("split"), m.group("spk"), m.group("book"), m.group("file"), m.group("seg")
