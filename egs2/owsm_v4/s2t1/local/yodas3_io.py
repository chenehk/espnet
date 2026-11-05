"""Reading YODAS v3 (or YODAS2) shards from the Hugging Face Hub.

A YODAS v3 shard is data/<lang>/audio/<shard>.tar, a webm and a json of
metadata and subtitles per recording. A YODAS2 shard is
data/<lang><NNN>/audio/<shard>.tar.gz of 24 kHz WAV, with the subtitles of the
whole shard in data/<lang><NNN>/text/<shard>.json and the lengths in
data/<lang><NNN>/duration/<shard>.txt; it is named <NNN>_<shard> here, e.g.
de/000_00000000 for data/de000/audio/00000000.tar.gz.
"""

import json
import logging
import os
import subprocess
import tarfile
import time

import numpy as np
import requests
from imageio_ffmpeg import get_ffmpeg_exe

FS = 16000
# A static build: Delta's ffmpeg module fails to load on some GPU nodes.
FFMPEG = get_ffmpeg_exe()
REPO_URL = {
    "yodas3": "https://huggingface.co/datasets/espnet/yodas3/resolve/main",
    "yodas2": "https://huggingface.co/datasets/espnet/yodas2/resolve/main",
}


def yodas2_subset(lang: str, shard: str):
    """(subset directory, file stem) of a YODAS2 shard, e.g. ("de000", "00000000")."""
    num, name = shard.split("_", 1)
    return f"{lang}{num}", name


def shard_url(lang: str, shard: str, source: str = "yodas3") -> str:
    if source == "yodas2":
        subset, name = yodas2_subset(lang, shard)
        return f"{REPO_URL[source]}/data/{subset}/audio/{name}.tar.gz"
    return f"{REPO_URL[source]}/data/{lang}/audio/{shard}.tar"


def hub_headers() -> dict:
    token = os.environ.get("HF_TOKEN")
    return {"Authorization": f"Bearer {token}"} if token else {}


class ResumableReader:
    """Sequential reader of a URL that reopens at the current offset when the
    connection drops, which the Hub does to streams left idle while the GPU
    is busy."""

    def __init__(self, url, headers=None, max_retries=50):
        self.url, self.headers, self.max_retries = url, headers or {}, max_retries
        self.pos, self.total, self.raw, self.reconnects = 0, None, None, 0
        self._open()

    def _open(self):
        headers = dict(self.headers)
        if self.pos:
            headers["Range"] = f"bytes={self.pos}-"
        r = requests.get(self.url, stream=True, timeout=60, headers=headers)
        r.raise_for_status()
        if self.total is None:
            self.total = int(r.headers["Content-Length"])
        r.raw.decode_content = True
        self.raw = r.raw

    def read(self, n=-1):
        for _ in range(self.max_retries):
            try:
                b = self.raw.read(n)
                if b or self.pos >= self.total:
                    break
            except Exception as e:
                logging.warning(f"stream dropped at {self.pos}: {type(e).__name__}")
            self.reconnects += 1
            time.sleep(2)
            self._open()
        else:
            raise RuntimeError(f"gave up after {self.max_retries} reconnects")
        self.pos += len(b)
        return b


def decode(data: bytes) -> np.ndarray:
    """Decode a webm to 16 kHz mono float32, as the alignment reads it."""
    r = subprocess.run(
        [FFMPEG, "-nostdin", "-v", "error", "-i", "pipe:0"]
        + ["-ac", "1", "-ar", str(FS), "-f", "f32le", "pipe:1"],
        input=data,
        capture_output=True,
    )
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-300:].decode(errors="replace"))
    return np.frombuffer(r.stdout, dtype=np.float32)


def _yodas2_metadata(lang, shard, headers):
    """{recording id: metadata} of a YODAS2 shard, in the YODAS v3 format."""
    subset, name = yodas2_subset(lang, shard)
    base = f"{REPO_URL['yodas2']}/data/{subset}"
    r = requests.get(f"{base}/duration/{name}.txt", headers=headers, timeout=120)
    r.raise_for_status()
    lengths = {}
    for line in r.text.splitlines():
        rec_id, sec = line.rsplit(None, 1)
        lengths[rec_id] = float(sec)
    r = requests.get(f"{base}/text/{name}.json", headers=headers, timeout=300)
    r.raise_for_status()
    meta = {}
    for entry in r.json():
        transcript = []
        # utterance ids are <recording id>-<index>-<start>-<end>, in centiseconds
        for utt_id, text in entry["text"].items():
            _, _, start, end = utt_id.rsplit("-", 3)
            start, end = int(start) * 10, int(end) * 10
            transcript.append({"start": start, "duration": end - start, "text": text})
        transcript.sort(key=lambda seg: seg["start"])
        rec_id = entry["audio_id"]
        meta[rec_id] = {"transcript": transcript, "length": lengths.get(rec_id, 0.0)}
    return meta


def recordings(lang, shard, source="yodas3", wanted=None, reader=None):
    """Yield (id, metadata, audio bytes) per recording of a shard, in stream
    order. Metadata has ``transcript`` (segments with start and duration in ms
    and text) and ``length`` in seconds; it is {} when missing. Audio is None
    when missing, or when the id is not in ``wanted``."""
    headers = hub_headers()
    reader = reader or ResumableReader(shard_url(lang, shard, source), headers)
    if source == "yodas2":
        meta = _yodas2_metadata(lang, shard, headers)
        tar = tarfile.open(fileobj=reader, mode="r|gz")
        for member in tar:
            if not member.isfile():
                continue
            rec_id = member.name.rsplit("/", 1)[-1].rsplit(".", 1)[0]
            m = meta.pop(rec_id, {})
            data = None
            if wanted is None or rec_id in wanted:
                data = tar.extractfile(member).read()
            yield rec_id, m, data
        for rec_id, m in meta.items():
            yield rec_id, m, None
        return

    pending_meta, pending_audio = {}, {}
    tar = tarfile.open(fileobj=reader, mode="r|")
    for member in tar:
        if not member.isfile():
            continue
        rec_id, ext = member.name.rsplit(".", 1)
        if ext == "json":
            pending_meta[rec_id] = json.loads(tar.extractfile(member).read())
        elif wanted is None or rec_id in wanted:
            pending_audio[rec_id] = tar.extractfile(member).read()
        else:
            pending_audio[rec_id] = None
        if rec_id in pending_meta and rec_id in pending_audio:
            yield rec_id, pending_meta.pop(rec_id), pending_audio.pop(rec_id)
    for rec_id in pending_meta.keys() | pending_audio.keys():
        yield rec_id, pending_meta.get(rec_id, {}), None
