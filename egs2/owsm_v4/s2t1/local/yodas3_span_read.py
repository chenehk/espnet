"""Read one time span out of a WebM/Opus recording, aligned to the time asked for.

YODAS v3 ships the YouTube download verbatim: WebM carrying Opus, with Matroska
clusters about 10 s long. A seek lands on the cluster boundary at or before the
target, so the decoder hands back up to one cluster of audio ahead of the span.
The lead-in has to be dropped; ``omniio`` 0.1.2 keeps it, which moves every span
that does not start on a cluster boundary.
"""

from __future__ import annotations

import io
from typing import Optional, Tuple, Union

import av
import numpy as np

Source = Union[bytes, bytearray, memoryview, str, io.IOBase]


def _frame_mono(frame: av.AudioFrame) -> np.ndarray:
    """One decoded frame as float32 mono in [-1, 1]."""
    arr = frame.to_ndarray()
    if arr.dtype.kind == "f":
        data = arr.astype(np.float32, copy=False)
    else:
        data = arr.astype(np.float32) / float(np.iinfo(arr.dtype).max)
    channels = frame.layout.nb_channels
    if frame.format.is_planar:
        return data.mean(axis=0) if data.shape[0] > 1 else data[0]
    flat = data.reshape(-1)
    if channels > 1:
        return flat.reshape(-1, channels).mean(axis=1)
    return flat


def read_span(
    source: Source,
    start_time: Optional[float] = None,
    end_time: Optional[float] = None,
) -> Tuple[np.ndarray, int]:
    """Return ``(samples, sample_rate)`` for ``[start_time, end_time)``, mono float32.

    ``source`` is a path, a file object, or the recording's bytes. Sample
    positions are counted from the first decoded frame rather than from each
    frame's own timestamp, so the millisecond resolution of Matroska timestamps
    costs at most one rounding at the start of the span instead of one per frame.
    """
    buf = io.BytesIO(bytes(source)) if isinstance(source, (bytes, bytearray, memoryview)) else source

    with av.open(buf, mode="r") as container:
        stream = container.streams.audio[0]
        rate = int(stream.rate)
        start = 0.0 if start_time is None else max(0.0, float(start_time))
        want_start = int(round(start * rate))
        want_end = None if end_time is None else int(round(float(end_time) * rate))

        if start > 0:
            container.seek(int(start / stream.time_base), stream=stream)

        pieces: list[np.ndarray] = []
        cursor: Optional[int] = None
        for frame in container.decode(audio=0):
            data = _frame_mono(frame)
            if cursor is None:
                pts = 0 if frame.pts is None else frame.pts
                cursor = int(round(float(pts * stream.time_base) * rate))
            first, cursor = cursor, cursor + len(data)
            if want_end is not None and first >= want_end:
                break
            if cursor <= want_start:
                continue
            lo = max(0, want_start - first)
            hi = len(data) if want_end is None else min(len(data), want_end - first)
            pieces.append(data[lo:hi])
            if want_end is not None and cursor >= want_end:
                break

    out = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
    return out, rate


def duration(source: Source) -> float:
    """Length of the recording in seconds, from the container header."""
    buf = io.BytesIO(bytes(source)) if isinstance(source, (bytes, bytearray, memoryview)) else source
    with av.open(buf, mode="r") as container:
        if container.duration is not None:
            return float(container.duration) / av.time_base
        stream = container.streams.audio[0]
        return float(stream.duration * stream.time_base)
