#!/usr/bin/env python3
"""Resolve one Granary v2 VoxPopuli leaf to spans in ``raw_audios`` and shard it.

Granary ships manifests only, so every record has to be turned back into a
``(file, start, end, text)`` the scorer can read. The offsets come from the
local ``unlabelled_v2.tsv`` index that ``build_index.py`` wrote, never from
``unlabelled_data/`` -- that directory is only 80.8% complete.

A shard is a set of whole events, because a grouped sequential read of
``raw_audios`` costs 9.51 ms per segment against 129 ms for random cold access
(exp-008). Shards are packed by audio seconds so the scoring tasks are even.

The manifest is read twice: once to size every event and build the
distributions, once to write the rows out. Holding 2.8 M records with their
transcripts in memory would cost several GB and buys nothing.

Writes, under ``--out``:

  shards/<nnnn>.jsonl.gz   the spans of a shard's events, in manifest order
  pilot.jsonl.gz           a small shard drawn the same way, for the rate probe
  spans_stats.json         duration and buffer-count distributions, and what
                           the encoder would have to do for the whole leaf
"""
from __future__ import annotations

import argparse
import collections
import glob
import gzip
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from granary_keys import voxpopuli_improved_key, voxpopuli_key  # noqa: E402

#: Upper edges of the duration histogram, in seconds. 26 and 52 are the
#: window boundaries at the default buffer and context, so the histogram
#: shows directly where the encoder cost steps up.
DUR_BINS = [0, 2, 5, 10, 15, 20, 26, 30, 40, 52, 60, 90, 120, 1e9]


def n_buffers(seconds, buffer_len=30.0, context_len=2.0, fs=16000):
    """How many windows ``s2t_align.CTCSegmentation.get_lpz`` would decode.

    It pads the speech by ``context_len`` at each end, walks it in steps of
    ``chunk_len`` taking a ``buffer_len`` slice each time, and stops *after*
    the first slice that runs short. So a span padded to exactly one window
    still costs two: the second slice is empty-but-short and is decoded. The
    arithmetic is in samples because the decoder truncates its lengths there.
    """
    chunk_sec = buffer_len - 2 * context_len
    if chunk_sec <= 0:
        raise ValueError(f"context {context_len} too long for buffer {buffer_len}")
    buf = int(fs * buffer_len)
    chunk = int(fs * chunk_sec)
    padded = int(round(seconds * fs)) + 2 * int(fs * context_len)
    if padded < buf:
        return 1
    return (padded - buf) // chunk + 2


def dur_bin(seconds):
    return next(i for i in range(len(DUR_BINS) - 1)
                if DUR_BINS[i] <= seconds < DUR_BINS[i + 1])


def load_segments(path):
    """``(event, segment_no) -> (start, end)`` from the local VoxPopuli index."""
    seg = {}
    with open(path) as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) == 4:
                seg[p[0] + "\x00" + p[1]] = (float(p[2]), float(p[3]))
    return seg


def load_set(path):
    with open(path) as fh:
        return {l.strip() for l in fh if l.strip()}


def read_jsonl_gz(path):
    with gzip.open(path, "rb") as fh:
        for raw in fh:
            yield json.loads(raw)


def resolve(record, segs, events, dropped, lang="de", corpus="voxpopuli"):
    """One Granary record as a span row, or None with ``dropped`` incremented.

    The two VoxPopuli leaves are read differently and the row says which.
    ``voxpopuli`` is the unlabelled audio: a span inside a whole sitting under
    ``raw_audios``, cut at the offsets in the local segment table.
    ``voxpopuli_improved`` is the transcribed portion, which is already one
    file per utterance under ``_transcribed_data``, so the file *is* the span.
    """
    tn = (record.get("tn_raw") or "").strip()
    if corpus == "voxpopuli_improved":
        key = voxpopuli_improved_key(record["audio_filepath"])
        if key is None:
            dropped["unparsed_key"] += 1
            return None
        stem, year = key
        if stem not in events:
            dropped["event_audio_missing"] += 1
            return None
        if not tn:
            dropped["empty_tn_raw"] += 1
            return None
        return {
            "seg_id": stem,
            "event": stem,
            "year": year,
            "segno": 0,
            "start": 0.0,
            "end": float(record.get("duration") or 0.0),
            "audio": os.path.join("_transcribed_data", lang, year, f"{stem}.ogg"),
            "whole_file": True,
            "granary_duration": float(record.get("duration") or 0.0),
            "high_quality": bool(record.get("high_quality")),
            "tn": tn,
            "itn": (record.get("itn_raw") or "").strip(),
        }

    key = voxpopuli_key(record["audio_filepath"])
    if key is None:
        dropped["unparsed_key"] += 1
        return None
    event, segno, year = key
    span = segs.get(event + "\x00" + segno)
    if span is None:
        dropped["not_in_local_index"] += 1
        return None
    if event not in events:
        dropped["event_audio_missing"] += 1
        return None
    if not tn:
        dropped["empty_tn_raw"] += 1
        return None
    return {
        "seg_id": f"{event}_{segno}",
        "event": event,
        "year": year,
        "segno": int(segno),
        "start": span[0],
        "end": span[1],
        "audio": os.path.join("raw_audios", lang, year, f"{event}.ogg"),
        "whole_file": False,
        "granary_duration": float(record.get("duration") or 0.0),
        "high_quality": bool(record.get("high_quality")),
        "tn": tn,
        "itn": (record.get("itn_raw") or "").strip(),
    }


def pack(events_by_sec, n_shards):
    """Greedy longest-first packing of events into ``n_shards`` even bins."""
    bins = [[] for _ in range(n_shards)]
    load = [0.0] * n_shards
    for event, sec in sorted(events_by_sec.items(), key=lambda kv: (-kv[1], kv[0])):
        i = min(range(n_shards), key=lambda j: load[j])
        bins[i].append(event)
        load[i] += sec
    return bins, load


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lang", default="de")
    ap.add_argument("--corpus", default="voxpopuli")
    ap.add_argument("--shards", type=int, default=64)
    ap.add_argument("--pilot-events", type=int, default=24)
    ap.add_argument("--pilot-stride", type=int, default=601,
                    help="take every Nth event for the pilot, so it spans the years")
    ap.add_argument("--buffer-len", type=float, default=30.0)
    ap.add_argument("--context-len", type=float, default=2.0)
    a = ap.parse_args(argv)

    print("SPANS STARTED", flush=True)
    os.makedirs(os.path.join(a.out, "shards"), exist_ok=True)

    if a.corpus == "voxpopuli_improved":
        segs = {}
        events = load_set(os.path.join(a.index, "transcribed", f"{a.lang}.txt"))
    else:
        segs = load_segments(os.path.join(a.index, "segments", f"{a.lang}.tsv"))
        events = load_set(os.path.join(a.index, "events", f"{a.lang}.txt"))
    print(f"index: {len(segs):,} segments, {len(events):,} files on disk", flush=True)

    pattern = os.path.join(a.manifests, a.lang, a.corpus, "*.jsonl.gz")
    manifests = sorted(p for p in glob.glob(pattern) if not p.endswith(".done"))
    if not manifests:
        sys.exit(f"no manifest at {pattern}")

    # pass 1: size every event, and measure what the encoder would have to do
    dropped = collections.Counter()
    totals = collections.Counter()
    dur_hist, hq_dur_hist, buf_hist = (collections.Counter() for _ in range(3))
    events_by_sec = collections.Counter()
    audio_sec = hq_audio_sec = buffer_sec = 0.0
    worst_dur_diff = 0.0
    for manifest in manifests:
        for rec in read_jsonl_gz(manifest):
            row = resolve(rec, segs, events, dropped, a.lang, a.corpus)
            if row is None:
                continue
            sec = row["end"] - row["start"]
            nb = n_buffers(sec, a.buffer_len, a.context_len)
            events_by_sec[row["event"]] += sec
            totals["records"] += 1
            audio_sec += sec
            buffer_sec += nb * a.buffer_len
            buf_hist[nb] += 1
            dur_hist[dur_bin(sec)] += 1
            worst_dur_diff = max(worst_dur_diff, abs(sec - row["granary_duration"]))
            if row["high_quality"]:
                totals["high_quality"] += 1
                hq_audio_sec += sec
                hq_dur_hist[dur_bin(sec)] += 1
            if totals["records"] % 500_000 == 0:
                print(f"  pass 1: {totals['records']:,} records", flush=True)
    print(f"pass 1 done: {totals['records']:,} records, {audio_sec / 3600:.1f} h, "
          f"{len(events_by_sec):,} events, dropped {dict(dropped)}", flush=True)

    bins, load = pack(events_by_sec, a.shards)
    shard_of = {e: i for i, evs in enumerate(bins) for e in evs}
    ordered = sorted(events_by_sec)
    pilot = set(ordered[:: max(1, a.pilot_stride)][: a.pilot_events])

    # pass 2: write each row to its shard, and the pilot events to their own file
    paths = [os.path.join(a.out, "shards", f"{i:04d}.jsonl.gz") for i in range(a.shards)]
    handles = [gzip.open(p + ".tmp", "wt", encoding="utf-8") for p in paths]
    pilot_path = os.path.join(a.out, "pilot.jsonl.gz")
    pilot_fh = gzip.open(pilot_path + ".tmp", "wt", encoding="utf-8")
    written = collections.Counter()
    pilot_buf = 0
    for manifest in manifests:
        for rec in read_jsonl_gz(manifest):
            row = resolve(rec, segs, events, collections.Counter(), a.lang, a.corpus)
            if row is None:
                continue
            row["n_buffers"] = n_buffers(row["end"] - row["start"],
                                         a.buffer_len, a.context_len)
            line = json.dumps(row, ensure_ascii=False) + "\n"
            handles[shard_of[row["event"]]].write(line)
            written["rows"] += 1
            if row["event"] in pilot:
                pilot_fh.write(line)
                written["pilot"] += 1
                pilot_buf += row["n_buffers"]
    for h in handles:
        h.close()
    pilot_fh.close()
    for p in paths + [pilot_path]:
        os.replace(p + ".tmp", p)
    if written["rows"] != totals["records"]:
        sys.exit(f"wrote {written['rows']} rows for {totals['records']} records")

    stats = {
        "lang": a.lang,
        "corpus": a.corpus,
        "manifests": [os.path.basename(p) for p in manifests],
        "counts": dict(totals),
        "dropped": dict(dropped),
        "events": len(events_by_sec),
        "audio_hours": audio_sec / 3600.0,
        "high_quality_hours": hq_audio_sec / 3600.0,
        "mean_segment_sec": audio_sec / max(1, totals["records"]),
        "worst_duration_diff_s": worst_dur_diff,
        "window": {
            "buffer_len_sec": a.buffer_len,
            "context_len_sec": a.context_len,
            "chunk_len_sec": a.buffer_len - 2 * a.context_len,
            "one_window_below_sec": a.buffer_len - 2 * a.context_len,
        },
        "buffers": {
            "histogram": {str(k): v for k, v in sorted(buf_hist.items())},
            "total": sum(k * v for k, v in buf_hist.items()),
            "mean_per_segment": sum(k * v for k, v in buf_hist.items())
            / max(1, totals["records"]),
            "encoder_hours": buffer_sec / 3600.0,
            "encoder_over_audio": buffer_sec / max(1e-9, audio_sec),
        },
        "duration_histogram": {
            f"{DUR_BINS[i]:g}-{DUR_BINS[i + 1]:g}": dur_hist.get(i, 0)
            for i in range(len(DUR_BINS) - 1)
        },
        "duration_histogram_high_quality": {
            f"{DUR_BINS[i]:g}-{DUR_BINS[i + 1]:g}": hq_dur_hist.get(i, 0)
            for i in range(len(DUR_BINS) - 1)
        },
        "shards": [
            {"shard": f"{i:04d}", "events": len(evs), "hours": load[i] / 3600.0}
            for i, evs in enumerate(bins)
        ],
        "pilot": {
            "events": len(pilot),
            "segments": written["pilot"],
            "hours": sum(events_by_sec[e] for e in pilot) / 3600.0,
            "buffers": pilot_buf,
        },
    }
    with open(os.path.join(a.out, "spans_stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps({k: v for k, v in stats.items() if k != "shards"}), flush=True)
    print("SPANS DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
