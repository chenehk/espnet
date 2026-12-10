#!/usr/bin/env python3
"""Measure how a VoxPopuli span is cut, three ways, and what each costs.

Two questions, one pass over the audio, because both need the same spans.

**Is the seek sample-accurate?** It is not. ``SoundFile.seek(a)`` on these Ogg
Vorbis files lands some way from ``a`` while ``tell()`` reports ``a``, so a
reader that seeks once per span shifts every span by an unknown amount. This
script searches for the shift that makes the seeked read identical to a
sequential decode, and reports its distribution.

**Is ``raw_audios`` cleaner than the pre-cut files?** exp-008 says the
difference between a raw read and a pre-cut file is "0.2014 sigma in feature
space", and attributes it to the pre-cut files' Vorbis re-encoding. If that
raw read seeked, part of the figure is the misalignment above rather than the
re-encoding. So the same spans are compared with the pre-cut file twice: once
cut by an exact sequential decode and once cut by a seek. If the exact arm is
much the smaller, the attribution does not hold.

**The feature distance is defined here, not taken from exp-008**, whose figure
has no script behind it. It is the mean absolute difference of log-mel frames
divided by the standard deviation of the reference's own log-mel values, over
the frames the two have in common. Both arms use that one definition, so the
ratio between them is meaningful even where the absolute number is not
comparable with exp-008's.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

import librosa
import numpy as np
import soundfile as sf

FS = 16000
N_MELS = 80
N_FFT = 512
HOP = 160  # the OWSM frontend's hop_length


def logmel(x):
    if len(x) < N_FFT:
        return np.zeros((N_MELS, 0), dtype=np.float32)
    m = librosa.feature.melspectrogram(y=np.asarray(x, dtype=np.float32), sr=FS,
                                       n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
    return np.log(m + 1e-10).astype(np.float32)


def feature_sigma(a, b):
    """Mean |a - b| over shared frames, in units of a's own standard deviation."""
    fa, fb = logmel(a), logmel(b)
    n = min(fa.shape[1], fb.shape[1])
    if n == 0:
        return None
    sd = float(fa[:, :n].std())
    if sd == 0:
        return None
    return float(np.abs(fa[:, :n] - fb[:, :n]).mean() / sd)


def best_lag(a, b, limit=2000, win=16000):
    """Sample lag that best aligns ``b`` to ``a``, by normalised correlation.

    The pre-cut files were written by the official segmenter with its own
    rounding, so their boundaries need not fall on the sample the index names.
    A frame or two of offset would otherwise be read as codec noise, so the
    two are aligned before their features are compared, and the lag is kept.
    """
    n = min(len(a), len(b))
    win = min(win, max(1024, n - 2 * limit))
    if n < win + 2 or win < 1024:
        return 0, 0.0
    c0 = max(limit, (n - win) // 2)
    ref = a[c0:c0 + win].astype(np.float64)
    ref = ref - ref.mean()
    nref = float(np.linalg.norm(ref))
    if nref == 0:
        return 0, 0.0
    lo, hi = max(0, c0 - limit), min(len(b), c0 + win + limit)
    seg = b[lo:hi].astype(np.float64)
    if len(seg) < win:
        return 0, 0.0
    num = np.correlate(seg, ref, mode="valid")
    cs = np.concatenate([[0.0], np.cumsum(seg * seg)])
    den = np.sqrt(np.maximum(cs[win:] - cs[:-win], 1e-20)) * nref
    ncc = num / den
    k = int(np.argmax(ncc))
    return (lo + k) - c0, float(ncc[k])


def compare(a, b, limit=2000):
    """``(sigma aligned, sigma as cut, lag, correlation)`` between two reads."""
    raw = feature_sigma(a, b)
    lag, ncc = best_lag(a, b, limit)
    if lag >= 0:
        aa, bb = a, b[lag:]
    else:
        aa, bb = a[-lag:], b
    n = min(len(aa), len(bb))
    return feature_sigma(aa[:n], bb[:n]), raw, lag, ncc


def exact_shift(seeked, full, a, limit):
    """The shift that makes a seeked read identical to the sequential decode."""
    n = len(seeked)
    if n == 0:
        return None
    for k in range(limit + 1):
        for s in ((0,) if k == 0 else (k, -k)):
            lo = a + s
            if lo < 0 or lo + n > len(full):
                continue
            if np.array_equal(seeked, full[lo:lo + n]):
                return s
    return None


def load_index(index, lang):
    by_event = {}
    with open(os.path.join(index, "segments", f"{lang}.tsv")) as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) == 4:
                by_event.setdefault(p[0], []).append((p[1], float(p[2]), float(p[3])))
    for v in by_event.values():
        v.sort(key=lambda r: r[1])
    return by_event


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--voxpopuli", default="/work/hdd/bbjs/shared/corpora/voxpopuli")
    ap.add_argument("--lang", default="de")
    ap.add_argument("--out", required=True)
    ap.add_argument("--events", type=int, default=10)
    ap.add_argument("--spans-per-event", type=int, default=30)
    ap.add_argument("--shift-limit", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=20261203)
    a = ap.parse_args(argv)

    print("PROBE STARTED", flush=True)
    rng = random.Random(a.seed)
    by_event = load_index(a.index, a.lang)
    events = sorted(by_event)
    rng.shuffle(events)

    shifts, rows = [], []
    used_events = 0
    for event in events:
        if used_events >= a.events:
            break
        year = event[:4]
        path = os.path.join(a.voxpopuli, "raw_audios", a.lang, year, f"{event}.ogg")
        if not os.path.exists(path):
            continue
        full, sr = sf.read(path, dtype="float32")
        if sr != FS:
            continue
        used_events += 1
        segs = by_event[event]
        pick = rng.sample(segs, min(a.spans_per_event, len(segs)))
        with sf.SoundFile(path) as fh:
            for segno, start, end in sorted(pick, key=lambda r: r[1]):
                lo, hi = int(round(start * FS)), int(round(end * FS))
                if hi > len(full):
                    continue
                exact = full[lo:hi]
                fh.seek(lo)
                seeked = fh.read(frames=hi - lo, dtype="float32")
                s = exact_shift(seeked, full, lo, a.shift_limit)
                shifts.append(s)
                pre = os.path.join(a.voxpopuli, "unlabelled_data", a.lang, year,
                                   f"{event}_{segno}.ogg")
                row = {"event": event, "segno": segno, "seconds": (hi - lo) / FS,
                       "seek_shift": s, "precut": os.path.exists(pre)}
                if row["precut"]:
                    cut, csr = sf.read(pre, dtype="float32")
                    if csr == FS:
                        row["precut_len_diff"] = int(len(cut) - len(exact))
                        for key, x, y in (("exact_vs_precut", exact, cut),
                                          ("seek_vs_precut", seeked, cut),
                                          ("exact_vs_seek", exact, seeked)):
                            sig, raw, lag, ncc = compare(x, y)
                            row[f"sigma_{key}"] = sig
                            row[f"sigma_unaligned_{key}"] = raw
                            row[f"lag_{key}"] = lag
                            row[f"ncc_{key}"] = ncc
                rows.append(row)
        print(f"  {event}: {len(pick)} spans ({used_events}/{a.events})", flush=True)

    known = [s for s in shifts if s is not None]
    nonzero = [s for s in known if s != 0]

    def summarise(key, subset=None):
        src = rows if subset is None else subset
        vals = [r[key] for r in src if r.get(key) is not None]
        if not vals:
            return None
        return {"n": len(vals), "mean": float(np.mean(vals)),
                "median": float(np.median(vals)), "sd": float(np.std(vals)),
                "p90": float(np.percentile(vals, 90)), "max": float(np.max(vals))}

    # The controlled comparison: on the spans where the seek happened to land
    # exactly, the two readers are the same bytes and must agree; the gap on
    # the rest is displacement and nothing else.
    landed = [r for r in rows if r.get("seek_shift") == 0]
    missed = [r for r in rows if r.get("seek_shift") != 0]

    with_precut = [r for r in rows if r.get("sigma_exact_vs_precut") is not None]
    out = {
        "lang": a.lang,
        "events": used_events,
        "spans": len(rows),
        "seek": {
            "spans_tested": len(shifts),
            "matched_within_limit": len(known),
            "unmatched_within_limit": len(shifts) - len(known),
            "shift_limit_samples": a.shift_limit,
            "exact": sum(1 for s in known if s == 0),
            # out of every span tested, not out of the ones a shift was found
            # for: a span with no matching shift is not an accurate read either
            "exact_pct": 100.0 * sum(1 for s in known if s == 0) / max(1, len(shifts)),
            "displaced_but_matched": sum(1 for s in known if s != 0),
            "max_abs_shift_samples": max((abs(s) for s in known), default=0),
            "max_abs_shift_ms": 1000.0 * max((abs(s) for s in known), default=0) / FS,
            "median_abs_shift_samples": float(np.median([abs(s) for s in nonzero]))
            if nonzero else 0.0,
        },
        "split_by_seek_accuracy": {
            "seek_landed_exactly": {
                "spans": len(landed),
                "sigma_exact_vs_precut": summarise("sigma_exact_vs_precut", landed),
                "sigma_seek_vs_precut": summarise("sigma_seek_vs_precut", landed),
            },
            "seek_displaced_or_unmatched": {
                "spans": len(missed),
                "sigma_exact_vs_precut": summarise("sigma_exact_vs_precut", missed),
                "sigma_seek_vs_precut": summarise("sigma_seek_vs_precut", missed),
            },
        },
        "precut": {
            "spans_with_precut_file": len(with_precut),
            "spans_without_precut_file": len(rows) - len(with_precut),
            "length_diff_samples": summarise("precut_len_diff"),
            "sigma_exact_vs_precut": summarise("sigma_exact_vs_precut"),
            "sigma_seek_vs_precut": summarise("sigma_seek_vs_precut"),
            "sigma_exact_vs_seek": summarise("sigma_exact_vs_seek"),
            "sigma_unaligned_exact_vs_precut": summarise("sigma_unaligned_exact_vs_precut"),
            "sigma_unaligned_seek_vs_precut": summarise("sigma_unaligned_seek_vs_precut"),
            "lag_exact_vs_precut": summarise("lag_exact_vs_precut"),
            "lag_seek_vs_precut": summarise("lag_seek_vs_precut"),
            "ncc_exact_vs_precut": summarise("ncc_exact_vs_precut"),
        },
        "feature_distance_definition": (
            "mean |log-mel(a) - log-mel(b)| over shared frames, divided by the "
            f"standard deviation of log-mel(a); {N_MELS} mels, n_fft {N_FFT}, "
            f"hop {HOP}, {FS} Hz. The two reads are first aligned by normalised "
            "cross-correlation over +-2000 samples, because the pre-cut files "
            "carry the official segmenter's own boundary rounding and a frame "
            "of offset would otherwise read as codec noise; the lag and the "
            "unaligned distance are reported beside it. Defined here, not "
            "taken from exp-008, whose figure has no script behind it."
        ),
        "rows": rows,
    }
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1), flush=True)
    print("PROBE DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
