"""A shard that is on local disk must be read from there, not from the Hub."""

import io
import json
import sys
import tarfile
import wave
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from yodas3_io import (  # noqa: E402
    LocalReader,
    ResumableReader,
    mirror_file,
    recordings,
    shard_path,
    shard_reader,
    shard_url,
)

LANG, SHARD = "de", "000_00000000"
SUBSET, NAME = "de000", "00000000"


def wav_bytes(seconds: float = 0.25, rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\0\0" * int(seconds * rate))
    return buf.getvalue()


@pytest.fixture
def mirror(tmp_path, monkeypatch):
    """A local copy of one YODAS2 shard, laid out as the Hub lays it out."""
    base = tmp_path / "data" / SUBSET
    (base / "audio").mkdir(parents=True)
    (base / "text").mkdir()
    (base / "duration").mkdir()

    payload = wav_bytes()
    with tarfile.open(base / "audio" / f"{NAME}.tar.gz", "w:gz") as tar:
        for rec_id in ("recA", "recB"):
            info = tarfile.TarInfo(f"./{rec_id}.wav")
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))

    (base / "duration" / f"{NAME}.txt").write_text("recA 0.25\nrecB 0.25\n")
    (base / "text" / f"{NAME}.json").write_text(
        json.dumps(
            [
                {"audio_id": rec_id, "text": {f"{rec_id}-0-10-20": "hallo"}}
                for rec_id in ("recA", "recB")
            ]
        )
    )
    monkeypatch.setenv("YODAS2_MIRROR", str(tmp_path))
    return tmp_path


def test_shard_url_is_the_mirror_path_under_the_repo(mirror):
    assert shard_path(LANG, SHARD, "yodas2") == f"data/{SUBSET}/audio/{NAME}.tar.gz"
    assert shard_url(LANG, SHARD, "yodas2").endswith(shard_path(LANG, SHARD, "yodas2"))


def test_reads_the_mirror_when_it_holds_the_shard(mirror):
    reader = shard_reader(LANG, SHARD, "yodas2")
    assert isinstance(reader, LocalReader)
    assert reader.read() == (mirror / shard_path(LANG, SHARD, "yodas2")).read_bytes()
    assert reader.pos == reader.total
    assert reader.reconnects == 0


def test_recordings_come_back_whole_from_the_mirror(mirror):
    got = {
        rec_id: (meta, data)
        for rec_id, meta, data in recordings(LANG, SHARD, "yodas2")
    }
    assert set(got) == {"recA", "recB"}
    for meta, data in got.values():
        assert data.startswith(b"RIFF")
        assert meta["length"] == 0.25
        assert meta["transcript"] == [{"start": 100, "duration": 100, "text": "hallo"}]


def test_falls_back_to_the_hub_for_a_shard_the_mirror_lacks(mirror, monkeypatch):
    assert mirror_file("data/xx000/audio/00000000.tar.gz", "yodas2") is None
    opened = {}
    monkeypatch.setattr(
        ResumableReader, "_open", lambda self: opened.setdefault("url", self.url)
    )
    reader = shard_reader("xx", "000_00000000", "yodas2")
    assert isinstance(reader, ResumableReader)
    assert opened["url"].startswith("https://huggingface.co/")


def test_no_mirror_configured_means_the_hub(monkeypatch):
    monkeypatch.delenv("YODAS2_MIRROR", raising=False)
    assert mirror_file(shard_path(LANG, SHARD, "yodas2"), "yodas2") is None
