"""Spans read out of a WebM/Opus recording must start where they were asked to."""

from fractions import Fraction
import sys
from pathlib import Path

import av
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from yodas3_span_read import duration, read_span  # noqa: E402

RATE = 48000
SECONDS = 60
CLUSTER_MS = 10_000  # what YODAS v3 recordings carry


def chirp(seconds: int = SECONDS, rate: int = RATE) -> np.ndarray:
    """A tone whose frequency rises with time, so any shift is audible to a correlator."""
    t = np.arange(seconds * rate, dtype=np.float64) / rate
    return (0.5 * np.sin(2 * np.pi * (200.0 + 40.0 * t) * t)).astype(np.float32)


@pytest.fixture(scope="module")
def recording(tmp_path_factory):
    """A WebM/Opus file with 10 s clusters, like the ones YouTube serves."""
    path = tmp_path_factory.mktemp("webm") / "chirp.webm"
    wave = chirp()
    with av.open(str(path), mode="w", format="webm") as container:
        container.metadata  # noqa: B018  - touch before muxing, as PyAV wants
        stream = container.add_stream("libopus", rate=RATE)
        stream.layout = "mono"
        block = RATE // 10
        for i in range(0, len(wave), block):
            chunk = wave[i: i + block]
            frame = av.AudioFrame.from_ndarray(
                np.ascontiguousarray(chunk[None, :]), format="fltp", layout="mono"
            )
            frame.rate = RATE
            frame.pts = i
            frame.time_base = Fraction(1, RATE)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    return path, wave


def lag_seconds(got, want, rate=RATE):
    """How far `got` sits from the start of `want`, in seconds (positive = late)."""
    n = min(len(got), len(want))
    a = got[:n] - got[:n].mean()
    b = want[:n] - want[:n].mean()
    c = np.correlate(b, a, "full")
    return (len(a) - 1 - int(np.argmax(np.abs(c)))) / rate


def test_duration(recording):
    path, _ = recording
    assert duration(str(path)) == pytest.approx(SECONDS, abs=0.2)


@pytest.mark.parametrize("start", [0.0, 3.0, 12.5, 27.3, 41.0])
def test_span_starts_where_asked(recording, start):
    path, wave = recording
    span, rate = read_span(str(path), start, start + 5.0)
    assert rate == RATE
    assert len(span) == pytest.approx(5 * RATE, abs=RATE // 100)
    want = wave[int(start * RATE): int((start + 5.0) * RATE)]
    assert abs(lag_seconds(span, want)) < 0.01


def test_accepts_bytes(recording):
    path, wave = recording
    blob = Path(path).read_bytes()
    span, _ = read_span(blob, 20.0, 22.0)
    want = wave[20 * RATE: 22 * RATE]
    assert abs(lag_seconds(span, want)) < 0.01


def test_reads_to_the_end_without_an_end_time(recording):
    path, _ = recording
    span, _ = read_span(str(path), SECONDS - 4.0)
    assert len(span) == pytest.approx(4 * RATE, abs=RATE // 10)


def test_omniio_keeps_the_cluster_lead_in(recording):
    """The gap this module exists to close; skipped where omniio is not installed."""
    omniio = pytest.importorskip("omniio.interface")
    path, wave = recording
    blob = Path(path).read_bytes()
    archive = Path(path).with_suffix(".bin")
    archive.write_bytes(blob)
    out = omniio.audio_read(str(archive), 0, len(blob), start_time=27.3, end_time=32.3)
    got = out.array[:, 0] if out.array.ndim == 2 else out.array
    want = wave[int(27.3 * RATE): int(32.3 * RATE)]
    assert abs(lag_seconds(got, want)) > 0.05, "omniio now trims the lead-in itself"
