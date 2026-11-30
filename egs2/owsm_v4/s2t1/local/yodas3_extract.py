"""Pass 2 of cleaning YODAS v3: write the audio of the kept utterances of one
shard.

The shard is streamed again, and for each recording with kept utterances
only those spans are decoded to 16 kHz mono and written, one after another
with a short silence between them, to one Ogg Opus file per recording. The
utterances are written to --rows_out with ``wav_path``, ``start_time`` and
``end_time`` pointing into that file; the times in the source recording are
kept as ``orig_start_time`` and ``orig_end_time``.

Writes DONE in --audio_dir last; a shard without it is incomplete.
"""

import argparse
import gzip
import json
import logging
import resource
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from yodas3_io import FS, LocalReader, decode, recordings, shard_reader


def get_parser():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--lang", required=True, help="YODAS language, e.g. en")
    parser.add_argument("--shard", required=True, help="Shard name, e.g. 0000")
    parser.add_argument("--source", choices=("yodas3", "yodas2"), default="yodas3")
    parser.add_argument(
        "--kept", type=Path, required=True, help="yodas3_filter.py output of the shard"
    )
    parser.add_argument("--audio_dir", type=Path, required=True)
    parser.add_argument("--rows_out", type=Path, required=True)
    parser.add_argument(
        "--gap", type=float, default=0.1, help="Seconds of silence between spans"
    )
    parser.add_argument("--workers", type=int, default=16)
    return parser


def write_recording(stem, data, utts, out_path, gap):
    """Decode one recording and write its kept spans; return the new rows."""
    audio = decode(data)
    pieces, rows, offset = [], [], 0
    silence = np.zeros(int(gap * FS), dtype=np.float32)
    for u in utts:
        span = audio[int(round(u["start_time"] * FS)) : int(round(u["end_time"] * FS))]
        if len(span) == 0:
            raise ValueError(
                f"{u['utt_id']} is outside the {len(audio) / FS:.1f}s audio"
            )
        if pieces:
            pieces.append(silence)
            offset += len(silence)
        pieces.append(span)
        rows.append(
            dict(
                u,
                wav_path=str(out_path),
                start_time=offset / FS,
                end_time=(offset + len(span)) / FS,
                orig_start_time=u["start_time"],
                orig_end_time=u["end_time"],
            )
        )
        offset += len(span)
    tmp = out_path.with_name(f".{out_path.name}.tmp")
    # libsndfile's default Opus setting, about 28 kbps at 16 kHz mono, gave
    # the same OWSM-CTC v4 WER as the source on 600 YODAS v3 English utterances
    sf.write(tmp, np.concatenate(pieces), FS, format="OGG", subtype="OPUS")
    tmp.rename(out_path)
    return rows, out_path.stat().st_size, len(audio) / FS


def main():
    args = get_parser().parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    t_start = time.time()
    done_marker = args.audio_dir / "DONE"
    done_marker.unlink(missing_ok=True)
    args.audio_dir.mkdir(parents=True, exist_ok=True)

    wanted = defaultdict(list)
    with gzip.open(args.kept, "rt", encoding="utf-8") as f:
        for line in f:
            u = json.loads(line)
            wanted[u["wav_id"]].append(u)
    for utts in wanted.values():
        utts.sort(key=lambda u: u["start_time"])

    stats = dict(lang=args.lang, shard=args.shard, n_rec=len(wanted), n_utt=0)
    stats.update(n_written=0, n_failed=0, kept_sec=0.0, bytes=0)
    stats.update(workers=args.workers, source_sec=0.0, longest_rec_sec=0.0)
    stats.update(read_bytes=0, from_mirror=False, reconnects=0)
    args.rows_out.parent.mkdir(parents=True, exist_ok=True)
    rows_tmp = args.rows_out.with_name(f".{args.rows_out.name}.tmp")
    futures = {}
    if wanted:
        reader = shard_reader(args.lang, args.shard, args.source)
        stats["from_mirror"] = isinstance(reader, LocalReader)
        logging.info(
            f"pass2 {args.lang}/{args.shard} from "
            f"{'mirror' if stats['from_mirror'] else 'hub'}: "
            f"{len(wanted)} recordings, {args.workers} workers"
        )
        pool = ThreadPoolExecutor(args.workers)
        # bounds the undecoded recordings held in memory
        slots = threading.BoundedSemaphore(2 * args.workers)
        for stem, _, data in recordings(
            args.lang, args.shard, args.source, wanted=wanted.keys(), reader=reader
        ):
            if data is None or stem in futures:
                continue
            slots.acquire()
            futures[stem] = pool.submit(
                write_recording,
                stem,
                data,
                wanted[stem],
                args.audio_dir / f"{stem}.opus",
                args.gap,
            )
            futures[stem].add_done_callback(lambda _: slots.release())
            if len(futures) == len(wanted):
                break
        stats["reconnects"] = reader.reconnects
        stats["read_bytes"] = reader.pos

    with gzip.open(rows_tmp, "wt", encoding="utf-8") as f:
        for stem in sorted(wanted):
            if stem not in futures:
                stats["n_failed"] += 1
                logging.error(f"{stem} is not in the shard")
                continue
            try:
                rows, nbytes, audio_sec = futures[stem].result()
            except Exception as e:
                stats["n_failed"] += 1
                logging.error(f"{stem}: {e!r}")
                continue
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                stats["kept_sec"] += row["end_time"] - row["start_time"]
            stats["n_utt"] += len(rows)
            stats["n_written"] += 1
            stats["bytes"] += nbytes
            stats["source_sec"] += audio_sec
            stats["longest_rec_sec"] = max(stats["longest_rec_sec"], audio_sec)
    stats["wall"] = time.time() - t_start
    # The decode runs in ffmpeg children, so their time and their peak are
    # charged to RUSAGE_CHILDREN, not to this process.
    mine = resource.getrusage(resource.RUSAGE_SELF)
    kids = resource.getrusage(resource.RUSAGE_CHILDREN)
    stats["peak_rss_mb"] = mine.ru_maxrss / 1024
    stats["peak_child_rss_mb"] = kids.ru_maxrss / 1024
    stats["cpu_sec"] = mine.ru_utime + mine.ru_stime + kids.ru_utime + kids.ru_stime
    (args.audio_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    logging.info(json.dumps(stats))
    if stats["n_failed"]:
        sys.exit(f"{stats['n_failed']} of {len(wanted)} recordings failed")
    rows_tmp.rename(args.rows_out)
    done_marker.touch()


if __name__ == "__main__":
    main()
