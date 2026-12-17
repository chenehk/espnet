"""Cleaned YODAS, in both of the shapes its source root can take.

The builder serves two consumers. Someone with only the published metadata
downloads it and cuts one Opus per *utterance*; someone who ran the cleaning
here already has one Opus per *recording* with offsets into it. The download
path is the shipped one and these tests pin it, so that teaching the builder
the local shape cannot change what an outside consumer gets.
"""

from __future__ import annotations

import gzip
import json

import numpy as np
import pytest
import soundfile as sf

from egs3.owsm_v4.esp2_s2t.dataset.sub_datasets.yodas2_cleaned import DatasetBuilder
from egs3.owsm_v4.esp2_s2t.dataset.utils import check_cache_row

RATE = 16000


def _utterance(utt_id, wav_path, start, end, text="hello"):
    return {
        "utt_id": utt_id,
        "wav_id": utt_id.split("_")[0],
        "wav_path": wav_path,
        "start_time": start,
        "end_time": end,
        "lang": "<afr>",
        "task": "<asr>",
        "text": text,
        "asr_text": text,
        "prev_text": "<na>",
        "text_with_time": f"<0.00> {text}<1.00>",
    }


def _write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")


def _opus(path, seconds, rate=RATE):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(
        str(path),
        np.zeros(int(seconds * rate), dtype="float32"),
        rate,
        format="OGG",
        subtype="OPUS",
    )


def _local_build(tmp_path, rate=RATE, done=True):
    """The tree ``yodas3.sh`` stage 4 writes: rows/ beside audio/."""
    root = tmp_path / "build"
    audio = root / "audio" / "af" / "000_00000000"
    _opus(audio / "REC.opus", 60.0, rate)
    if done:
        (audio / "DONE").touch()
    _write_rows(
        root / "rows" / "af" / "000_00000000.jsonl.gz",
        [
            _utterance(
                "REC_000000000_000028287_afr_asr", str(audio / "REC.opus"), 0.0, 28.2
            ),
            _utterance(
                "REC_000028630_000055972_afr_asr", str(audio / "REC.opus"), 28.3, 55.6
            ),
        ],
    )
    return root


def _downloaded(tmp_path, done=True):
    """The tree ``prepare_source`` writes: published data/ plus cut audio/."""
    root = tmp_path / "download"
    audio = root / "audio" / "af" / "000_00000000"
    audio.mkdir(parents=True, exist_ok=True)
    if done:
        (audio / "DONE").touch()
    _write_rows(
        root / "data" / "af" / "af-00000.jsonl.gz",
        [
            _utterance(
                "REC_000000000_000028287_afr_asr",
                "yodas2://af/000_00000000/REC",
                10.0,
                38.2,
            )
        ],
    )
    return root


def _rows(root, **kwargs):
    return list(DatasetBuilder().iter_rows(root, "train", **kwargs))


# --------------------------------------------------------------------------
# The local pass-2 build
# --------------------------------------------------------------------------


def test_a_pass_2_build_is_a_valid_source_root(tmp_path):
    assert DatasetBuilder().is_valid_source_root(_local_build(tmp_path))


def test_a_pass_2_build_is_not_downloaded_again(tmp_path, monkeypatch):
    """``prepare_source`` must not reach the Hub for audio that is on disk."""
    root = _local_build(tmp_path)
    monkeypatch.setenv("YODAS2_CLEANED", str(root))

    def _refuse(*_args, **_kwargs):
        raise AssertionError("prepare_source tried to download a local build")

    monkeypatch.setattr("huggingface_hub.snapshot_download", _refuse)
    DatasetBuilder().prepare_source()


def test_a_pass_2_row_keeps_its_file_and_its_own_offsets(tmp_path):
    root = _local_build(tmp_path)
    rows = _rows(root)
    assert [row["utt_id"] for row in rows] == [
        "REC_000000000_000028287_afr_asr",
        "REC_000028630_000055972_afr_asr",
    ]
    audio = str(root / "audio" / "af" / "000_00000000" / "REC.opus")
    assert [row["wav_path"] for row in rows] == [audio, audio]
    assert [(row["start_time"], row["end_time"]) for row in rows] == [
        (0.0, 28.2),
        (28.3, 55.6),
    ]
    assert [row["lang"] for row in rows] == ["afr", "afr"]
    assert [row["task"] for row in rows] == ["asr", "asr"]
    assert rows[0]["text"] == "<0.00> hello<1.00>"
    for row in rows:
        check_cache_row(row)


def test_a_pass_2_build_honours_languages_and_limit(tmp_path):
    root = _local_build(tmp_path)
    assert len(_rows(root, limit=1)) == 1
    assert _rows(root, languages=["de"]) == []
    assert len(_rows(root, languages=["af"])) == 2


@pytest.mark.parametrize(
    "broken, expected",
    [
        ({"done": False}, "pass 2 has not finished this shard"),
        ({"rate": 24000}, "24000 Hz"),
    ],
)
def test_a_bad_pass_2_shard_is_recorded_rather_than_raised(tmp_path, broken, expected):
    root = _local_build(tmp_path, **broken)
    failures = tmp_path / "failures.jsonl"
    with failures.open("w", encoding="utf-8") as handle:
        assert _rows(root, failures=handle) == []
    recorded = [json.loads(line) for line in failures.read_text("utf-8").splitlines()]
    assert len(recorded) == 1
    assert recorded[0]["shard"] == "af/000_00000000"
    assert expected in recorded[0]["error"]


def test_a_pass_2_shard_whose_audio_vanished_is_recorded(tmp_path):
    root = _local_build(tmp_path)
    (root / "audio" / "af" / "000_00000000" / "REC.opus").unlink()
    failures = tmp_path / "failures.jsonl"
    with failures.open("w", encoding="utf-8") as handle:
        assert _rows(root, failures=handle) == []
    assert "is missing" in failures.read_text("utf-8")


# --------------------------------------------------------------------------
# The published-metadata download, which must not change
# --------------------------------------------------------------------------


def test_published_metadata_alone_is_still_a_valid_source_root(tmp_path):
    """The audio is checked per shard there, so metadata is enough."""
    root = tmp_path / "metadata-only"
    _write_rows(root / "data" / "af" / "af-00000.jsonl.gz", [])
    assert DatasetBuilder().is_valid_source_root(root)


def test_a_downloaded_row_still_names_one_file_per_utterance_rebased_to_zero(tmp_path):
    """``prepare_source`` cuts the span out, so the file *is* the span."""
    root = _downloaded(tmp_path)
    (row,) = _rows(root)
    assert row["wav_path"] == str(
        root / "audio" / "af" / "000_00000000" / "REC_000000000_000028287_afr_asr.opus"
    )
    assert row["start_time"] == 0.0
    assert row["end_time"] == pytest.approx(28.2)
    check_cache_row(row)


def test_a_downloaded_root_still_downloads(tmp_path, monkeypatch):
    """The mode is chosen by shape; a metadata root must not take the shortcut."""
    root = _downloaded(tmp_path)
    monkeypatch.setenv("YODAS2_CLEANED", str(root))
    called = []
    monkeypatch.setattr(
        "huggingface_hub.snapshot_download",
        lambda **kwargs: called.append(kwargs) or str(root),
    )
    DatasetBuilder().prepare_source()
    assert [call["repo_id"] for call in called] == ["espnet/yodas2-clean-metadata"]


def test_a_downloaded_shard_without_done_is_skipped(tmp_path):
    root = _downloaded(tmp_path, done=False)
    failures = tmp_path / "failures.jsonl"
    with failures.open("w", encoding="utf-8") as handle:
        assert _rows(root, failures=handle) == []
    assert "audio not prepared for this shard" in failures.read_text("utf-8")
