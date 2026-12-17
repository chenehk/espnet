"""MLS spans are checked against the audio that is actually there.

Two defects, one symptom. ``segments.txt`` describes a whole LibriVox
recording and the copy on disk may be shorter, so a span can run past the end
of its file -- which does not fail at build time but inside a dataloader
worker, taking the training run with it. Why it was shorter is the second
defect: a recording is a URL, not an mp3 basename, and 248 stems in English
train are claimed by two LibriVox projects each.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from egs3.owsm_v4.esp2_s2t.dataset.sub_datasets.mls import DatasetBuilder
from egs3.owsm_v4.esp2_s2t.dataset.sub_datasets.mls import builder as builder_module

RATE = 16000
BASE = "http://www.archive.org/download"


@pytest.fixture(autouse=True)
def _fresh_collision_cache():
    """The collision set is cached per split directory; tests reuse names."""
    builder_module.colliding_stems.cache_clear()
    yield
    builder_module.colliding_stems.cache_clear()


@pytest.fixture
def expect_collisions(monkeypatch):
    """Set how many colliding stems this synthetic split is meant to have."""

    def _set(count):
        monkeypatch.setitem(
            builder_module.EXPECTED_COLLIDING_STEMS, "mls_english/train", count
        )

    return _set


def digest_key(url):
    """The fallback name, as ``recording_key`` spells it."""
    stem = url.rsplit("/", 1)[-1].removesuffix(".mp3")
    return f"{stem}_{hashlib.blake2b(url.encode(), digest_size=4).hexdigest()}"


def write_split(tmp_path, per_url):
    """Write an MLS split whose segments name ``{url: [(start, end), ...]}``."""
    split_dir = tmp_path / "mls" / "mls_english" / "train"
    split_dir.mkdir(parents=True, exist_ok=True)
    segments, transcripts = [], []
    for index, url in enumerate(sorted(per_url)):
        for order, (start, end) in enumerate(per_url[url]):
            utt_id = f"{100 + index}_1_{order:06d}"
            segments.append(f"{utt_id} {url} {start} {end}")
            transcripts.append(f"{utt_id} hello there")
    (split_dir / "segments.txt").write_text("\n".join(segments) + "\n", "utf-8")
    (split_dir / "transcripts.txt").write_text("\n".join(transcripts) + "\n", "utf-8")
    return split_dir


def write_long_audio(tmp_path, seconds_by_key):
    """Write one long recording per key, from ``{key: seconds}``."""
    audio_dir = tmp_path / "long" / "mls_english" / "train"
    audio_dir.mkdir(parents=True, exist_ok=True)
    for key, seconds in seconds_by_key.items():
        sf.write(
            str(audio_dir / f"{key}.flac"),
            np.zeros(int(seconds * RATE), dtype="float32"),
            RATE,
            format="FLAC",
            subtype="PCM_16",
        )
    return audio_dir


def rows_and_failures(tmp_path):
    """Run ``iter_rows`` over the synthetic corpus, collecting both outputs."""
    failures = tmp_path / "failures.jsonl"
    with failures.open("w", encoding="utf-8") as handle:
        rows = list(
            DatasetBuilder().iter_rows(
                tmp_path / "mls",
                "train",
                failures=handle,
                languages=["en"],
                long_audio_dir=str(tmp_path / "long"),
            )
        )
    recorded = [
        json.loads(line) for line in failures.read_text("utf-8").splitlines() if line
    ]
    return rows, recorded


# Three 10 s utterances pack into one 30 s span, so each triple is one row.
WHOLE = [(0.0, 10.0), (10.0, 20.0), (20.0, 30.0)]
TAIL = [(30.0, 40.0), (40.0, 50.0), (50.0, 60.0)]
SOLO = f"{BASE}/only_librivox/book_64kb.mp3"


# --------------------------------------------------------------------------
# A span may not run past the end of its file
# --------------------------------------------------------------------------


def test_every_span_inside_the_recording_is_kept(tmp_path, expect_collisions):
    expect_collisions(0)
    write_split(tmp_path, {SOLO: WHOLE + TAIL})
    write_long_audio(tmp_path, {"book_64kb": 60.0})
    rows, recorded = rows_and_failures(tmp_path)
    assert [(row["start_time"], row["end_time"]) for row in rows] == [
        (0.0, 30.0),
        (30.0, 60.0),
    ]
    assert recorded == []


def test_a_span_past_the_end_is_dropped_and_recorded(tmp_path, expect_collisions):
    """The file stops at 30 s; segments.txt describes a minute."""
    expect_collisions(0)
    write_split(tmp_path, {SOLO: WHOLE + TAIL})
    write_long_audio(tmp_path, {"book_64kb": 30.0})
    rows, recorded = rows_and_failures(tmp_path)
    assert [(row["start_time"], row["end_time"]) for row in rows] == [(0.0, 30.0)]
    assert len(recorded) == 1
    assert recorded[0]["utt_id"] == "MLS_en_book_64kb_000030000_000060000_en_asr"
    assert "is 30.00s long" in recorded[0]["error"]


def test_a_recording_shorter_than_its_first_span_yields_nothing(
    tmp_path, expect_collisions
):
    expect_collisions(0)
    write_split(tmp_path, {SOLO: WHOLE})
    write_long_audio(tmp_path, {"book_64kb": 5.0})
    rows, recorded = rows_and_failures(tmp_path)
    assert rows == []
    assert len(recorded) == 1


# --------------------------------------------------------------------------
# A recording is a URL, not an mp3 basename
# --------------------------------------------------------------------------

LOWER = f"{BASE}/a_project_librivox/chapter_01_64kb.mp3"
HIGHER = f"{BASE}/b_project_librivox/chapter_01_64kb.mp3"


@pytest.fixture
def collision(tmp_path, expect_collisions):
    """One stem, two LibriVox projects, each reading its own thirty seconds."""
    expect_collisions(1)
    return write_split(tmp_path, {LOWER: WHOLE, HIGHER: WHOLE})


def test_a_shared_stem_renames_one_recording_not_both(collision):
    colliding = builder_module.colliding_stems(collision)
    assert list(colliding) == ["chapter_01_64kb"]
    assert colliding["chapter_01_64kb"] == [LOWER, HIGHER]
    assert builder_module.recording_key(LOWER, "stem", colliding) == "chapter_01_64kb"
    assert builder_module.recording_key(HIGHER, "stem", colliding) == digest_key(HIGHER)


def test_an_uncontested_stem_is_untouched(collision):
    """The rule must not rename the recordings that share nothing."""
    colliding = builder_module.colliding_stems(collision)
    assert builder_module.recording_key(SOLO, "stem", colliding) == "book_64kb"


def test_without_the_collision_set_both_recordings_collapse_onto_one_key():
    """What the builder used to do, and why the set has to be threaded through."""
    assert builder_module.recording_key(LOWER, "stem") == builder_module.recording_key(
        HIGHER, "stem"
    )


def test_the_two_recordings_become_two_groups_not_one_merged_timeline(
    tmp_path, collision
):
    """Merging them is what put spans past the end of their file."""
    colliding = builder_module.colliding_stems(collision)
    audio_dir = tmp_path / "long" / "mls_english" / "train"
    groups = list(
        DatasetBuilder().groups(collision, "en", audio_dir, "stem", colliding)
    )
    assert len(groups) == 2
    assert sorted(len(utterances) for _key, _path, utterances in groups) == [3, 3]
    assert {path.name for _key, path, _utterances in groups} == {
        "chapter_01_64kb.flac",
        f"{digest_key(HIGHER)}.flac",
    }


def test_each_recording_is_read_from_its_own_file(tmp_path, collision):
    """End to end: two files, two rows, neither span past its own end."""
    write_long_audio(tmp_path, {"chapter_01_64kb": 30.0, digest_key(HIGHER): 30.0})
    rows, recorded = rows_and_failures(tmp_path)
    assert recorded == []
    assert len(rows) == 2
    assert {Path(row["wav_path"]).name for row in rows} == {
        "chapter_01_64kb.flac",
        f"{digest_key(HIGHER)}.flac",
    }
    assert all(row["end_time"] == 30.0 for row in rows)


def test_an_unexpected_collision_count_fails_loudly(tmp_path, expect_collisions):
    """A derived rule needs the stability warning a hard-coded list would give."""
    expect_collisions(7)
    split_dir = write_split(tmp_path, {LOWER: WHOLE, HIGHER: WHOLE})
    with pytest.raises(RuntimeError, match="expected 7"):
        builder_module.colliding_stems(split_dir)
