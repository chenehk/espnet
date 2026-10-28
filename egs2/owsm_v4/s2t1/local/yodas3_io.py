"""Reading YODAS v3 shards from the Hugging Face Hub."""

import logging
import os
import subprocess
import time

import numpy as np
import requests
from imageio_ffmpeg import get_ffmpeg_exe

FS = 16000
# A static build: Delta's ffmpeg module fails to load on some GPU nodes.
FFMPEG = get_ffmpeg_exe()
REPO_URL = "https://huggingface.co/datasets/espnet/yodas3/resolve/main"


def shard_url(lang: str, shard: str) -> str:
    return f"{REPO_URL}/data/{lang}/audio/{shard}.tar"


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
