#!/usr/bin/env python3
"""Score one shard of Granary VoxPopuli spans with the OWSM CTC aligner.

Nothing is re-segmented: each record's span and each record's transcript are
Granary's, and the only thing measured is how well the OWSM-CTC model can
reconcile the two. That is the same quantity ``yodas3_filter.py`` thresholds
on, so the scores are on the scale of the thresholds in exp-012.

**Why this does not just call ``CTCSegmentation``.** ``get_lpz`` batches the
30-s windows *within one call*, and a lone 28-s span offers it two. Calling
the aligner once per span would leave the GPU at a batch of two all day. So
the windows of many spans are pooled into one encoder batch here, and the
per-span CTC segmentation -- which is cheap and runs on the CPU -- is done
afterwards, span by span, exactly as ``CTCSegmentation.__call__`` does it.

Audio is read from ``raw_audios`` (never ``unlabelled_data/``, 80.8% complete)
one whole sitting at a time, with the next sitting prefetched on a worker
thread so the decode does not idle the GPU. The sitting is decoded in full
rather than seeked into: libsndfile's Ogg Vorbis seek is not sample-accurate
on these files -- it lands up to 3,205 samples (200 ms) from the position
asked for, while ``tell()`` reports that position -- so ``--read_mode seek``
is kept only for the measurement that established it.

Writes <out_dir>/<shard>.jsonl.gz with one row per span, and
<out_dir>/<shard>.stats.json with the measured rate.
"""
from __future__ import annotations

import argparse
import collections
import copy
import gzip
import json
import logging
import os
import queue
import resource
import sys
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from granary_spans import n_buffers  # noqa: E402

from espnet2.bin.ctc_segment import CTCSegmentationTask  # noqa: E402
from espnet2.bin.s2t_align import CTCSegmentation  # noqa: E402
from espnet2.torch_utils.device_funcs import to_device  # noqa: E402
from espnet_model_zoo.downloader import ModelDownloader  # noqa: E402

FS = 16000


def get_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--spans", type=Path, required=True, help="a shard of granary_spans.py")
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--name", default=None, help="output stem; default the spans stem")
    p.add_argument("--voxpopuli", default="/work/hdd/bbjs/shared/corpora/voxpopuli")
    p.add_argument("--lang", default="de")
    p.add_argument("--lang_sym", default="deu")
    p.add_argument("--aligner", default="espnet/owsm_ctc_v4_1B")
    p.add_argument("--text_field", default="tn", choices=("tn", "itn"))
    p.add_argument("--also_score", default=None, choices=(None, "tn", "itn"),
                   help="score every span a second time under this field too")
    p.add_argument("--batch_buffers", type=int, default=32,
                   help="30-s windows per encoder forward, pooled across spans")
    p.add_argument("--lpz_chunk", type=int, default=8,
                   help="windows per full-vocabulary log_softmax; bounds peak memory")
    p.add_argument("--accum", type=int, default=8,
                   help="encoder batches gathered before the CPU-side segmentation")
    p.add_argument("--context_len", type=float, default=2.0,
                   help="must match the pass that set the thresholds (exp-006 used 2)")
    p.add_argument("--read_mode", choices=("seek", "full"), default="full",
                   help="full decodes the whole sitting; seek is faster and WRONG "
                        "-- libsndfile's Ogg Vorbis seek lands up to 3,205 samples "
                        "off and tell() reports the position asked for")
    p.add_argument("--max_segments", type=int, default=0, help="0 = all")
    p.add_argument("--verify", type=int, default=0,
                   help="check this many spans against stock CTCSegmentation first")
    p.add_argument("--verify_tol", type=float, default=0.02,
                   help="bf16 autocast arm: what batch-composition noise may cost")
    p.add_argument("--verify_tol_fp32", type=float, default=1e-6,
                   help="fp32 arm: sharing the lpz cannot change a score, so any "
                        "difference here is a bug and the job stops")
    p.add_argument("--prefetch", type=int, default=2, help="events read ahead")
    return p


def load_spans(path, max_segments=0):
    """The shard's rows, grouped into events in (year, event, segno) order."""
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    rows.sort(key=lambda r: (r["year"], r["event"], r["segno"]))
    if max_segments:
        rows = rows[:max_segments]
    events = []
    for r in rows:
        if not events or events[-1][0] != r["event"]:
            events.append((r["event"], r["year"], []))
        events[-1][2].append(r)
    return events, len(rows)


def read_event(root, lang, event, year, rows, mode):
    """The audio of every span of one event, plus the seconds of read time.

    A row of the transcribed leaf names a file that *is* the utterance, so
    there is nothing to cut and the read mode does not apply.
    """
    path = os.path.join(root, rows[0].get(
        "audio", os.path.join("raw_audios", lang, year, f"{event}.ogg")))
    t0 = time.time()
    out = []
    if rows[0].get("whole_file"):
        for r in rows:
            p = os.path.join(root, r["audio"])
            audio, sr = sf.read(p, dtype="float32")
            if sr != FS:
                raise ValueError(f"{p} is {sr} Hz, not {FS}")
            out.append(audio)
        return out, time.time() - t0
    if mode == "full":
        audio, sr = sf.read(path, dtype="float32")
        if sr != FS:
            raise ValueError(f"{path} is {sr} Hz, not {FS}")
        for r in rows:
            out.append(audio[int(round(r["start"] * FS)):int(round(r["end"] * FS))])
    else:
        with sf.SoundFile(path) as fh:
            if fh.samplerate != FS:
                raise ValueError(f"{path} is {fh.samplerate} Hz, not {FS}")
            for r in rows:
                a = int(round(r["start"] * FS))
                b = int(round(r["end"] * FS))
                fh.seek(a)
                out.append(fh.read(frames=b - a, dtype="float32", always_2d=False))
    return out, time.time() - t0


def reader_thread(q, root, lang, events, mode, prefetch):
    for event, year, rows in events:
        try:
            spans, secs = read_event(root, lang, event, year, rows, mode)
            q.put((event, rows, spans, secs, None))
        except Exception as e:  # one unreadable sitting must not kill the shard
            q.put((event, rows, None, 0.0, repr(e)[:300]))
    q.put(None)


class BatchedScorer:
    """OWSM-CTC alignment confidence for independent (span, text) pairs."""

    def __init__(self, aligner, batch_buffers=32, lpz_chunk=8):
        self.a = aligner
        self.batch_buffers = batch_buffers
        self.lpz_chunk = lpz_chunk
        self.buffer_len_sec = aligner.s2t_train_args.preprocessor_conf["speech_length"]
        self.context_sec = aligner.context_len_in_secs
        self.chunk_sec = self.buffer_len_sec - 2 * self.context_sec
        if self.chunk_sec <= 0:
            raise ValueError("context_len_in_secs is at least half the window")
        self.buffer_len = int(FS * self.buffer_len_sec)
        self.chunk_len = int(FS * self.chunk_sec)
        self.context = int(FS * self.context_sec)
        self.context_frames = int(aligner.frames_per_sec * self.context_sec)
        self.lang_id = aligner.token_list.index(aligner.lang_sym)
        self.task_id = aligner.token_list.index(aligner.task_sym)
        # the CPU-side tokenization and alignment are serialized with the GPU,
        # so the budget is only readable if the two are timed apart
        self.t_prepare = self.t_posteriors = self.t_segment = 0.0
        self.autocast = True

    def windows(self, speech):
        """The windows ``get_lpz`` would cut, and the samples they stand for."""
        speech = np.pad(np.asarray(speech, dtype=np.float32), (self.context, self.context))
        out = []
        for i in range(0, len(speech), self.chunk_len):
            w = speech[i:i + self.buffer_len]
            if len(w) < self.buffer_len:
                out.append(np.pad(w, (0, self.buffer_len - len(w))))
                break
            out.append(w)
        return out, len(out) * self.chunk_len

    @torch.no_grad()
    def _encode(self, windows):
        speech = torch.from_numpy(np.stack(windows)).to(
            getattr(torch, self.a.dtype)
        )
        n = speech.size(0)
        lens = speech.new_full([n], dtype=torch.long, fill_value=speech.size(1))
        text_prev = torch.tensor([self.a.s2t_model.na], dtype=torch.long).repeat(n, 1)
        prefix = torch.tensor([self.lang_id, self.task_id], dtype=torch.long).repeat(n, 1)
        batch = to_device(
            {
                "speech": speech,
                "speech_lengths": lens,
                "text_prev": text_prev,
                "text_prev_lengths": text_prev.new_full([n], dtype=torch.long,
                                                        fill_value=text_prev.size(1)),
                "prefix": prefix,
                "prefix_lengths": prefix.new_full([n], dtype=torch.long,
                                                  fill_value=prefix.size(-1)),
            },
            device=self.a.device,
        )
        enc, _ = self.a.s2t_model.encode(**batch)
        if isinstance(enc, tuple):
            enc = enc[0]
        enc = enc[:, 2:]  # the language and task symbols
        if self.context_frames:
            enc = enc[:, self.context_frames:-self.context_frames]
        return enc

    @torch.no_grad()
    def _posteriors(self, windows, keep_per_window):
        """Log posteriors of each window, already cut to its span's columns.

        The encoder runs over ``batch_buffers`` windows at a time; the
        full-vocabulary projection that follows is the memory peak, so it is
        taken ``lpz_chunk`` windows at a time out of the same encoder output.
        """
        amp = self.autocast and self.a.device.startswith("cuda")
        out = []
        for i in range(0, len(windows), self.batch_buffers):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
                enc = self._encode(windows[i:i + self.batch_buffers])
                for j in range(0, enc.size(0), self.lpz_chunk):
                    log_p = self.a.ctc.log_softmax(enc[j:j + self.lpz_chunk]).detach()
                    for k in range(log_p.size(0)):
                        keep = keep_per_window[i + j + k]
                        out.append(log_p[k][:, keep].float().cpu().numpy())
                    del log_p
            del enc
        return out

    def score(self, items):
        """``items`` are ``(name, texts, speech)``; one result list per item.

        A result is ``(confidence, start, end)`` in the span's own time frame,
        or ``None`` where the text tokenized to nothing.

        Every text form of a span reads the same posteriors. The lpz depends
        on the audio alone -- ``get_lpz``'s ``token_ids`` only chooses which
        columns of a full-vocabulary log-softmax survive -- so the column set
        is the union over the span's forms and the encoder runs **once**,
        however many forms there are.
        """
        prepared, windows, keep_per_window = [], [], []
        t0 = time.time()
        for name, texts, speech in items:
            tasks = []
            for text in texts:
                text = " ".join(str(text).split())
                if not text or len(speech) == 0:
                    tasks.append(None)
                    continue
                try:
                    task = self.a.prepare_segmentation_task(
                        f"{name} {text}", None, name)
                except Exception as e:
                    logging.error(f"{name}: tokenization failed: {e!r}")
                    tasks.append(None)
                    continue
                gt = task.ground_truth_mat
                ok = gt.size and bool((gt >= 0).any())
                tasks.append(task if ok else None)
            live = [t for t in tasks if t is not None]
            if not live:
                prepared.append((tasks, None, 0, 0, 0))
                continue
            keep = np.union1d(
                np.concatenate([t.ground_truth_mat[t.ground_truth_mat >= 0]
                                for t in live]),
                [self.a.config.blank],
            )
            keep_t = torch.as_tensor(keep, dtype=torch.long, device=self.a.device)
            w, valid = self.windows(speech)
            prepared.append((tasks, keep, valid, len(windows), len(w)))
            windows.extend(w)
            keep_per_window.extend([keep_t] * len(w))

        self.t_prepare += time.time() - t0
        t0 = time.time()
        posts = self._posteriors(windows, keep_per_window) if windows else []
        self.t_posteriors += time.time() - t0

        t0 = time.time()
        results = []
        for tasks, keep, valid, off, n_w in prepared:
            if keep is None:
                results.append([None] * len(tasks))
                continue
            lpz = np.concatenate(posts[off:off + n_w], axis=0)
            self.a.config.set(**self.a.get_timing_config(valid, lpz.shape[0]))
            config = copy.copy(self.a.config)
            # every form indexes the one shared column set, so the blank has
            # to be renumbered against that set and not against its own
            config.blank = int(np.searchsorted(keep, self.a.config.blank))
            config.char_list = [self.a.config.char_list[i] for i in keep]
            row = []
            for task in tasks:
                if task is None:
                    row.append(None)
                    continue
                gt = task.ground_truth_mat
                pruned = CTCSegmentationTask(
                    config=config,
                    name=task.name,
                    text=task.text,
                    ground_truth_mat=np.where(gt >= 0, np.searchsorted(keep, gt), -1),
                    utt_begin_indices=task.utt_begin_indices,
                    utt_ids=task.utt_ids,
                    lpz=lpz,
                )
                try:
                    start, end, conf = self.a.get_segments(pruned)["segments"][0]
                except Exception as e:  # one bad span must not kill a shard
                    logging.error(f"{task.name}: alignment failed: {e!r}")
                    row.append(None)
                    continue
                row.append((float(conf), float(start), float(end)))
            results.append(row)
        self.t_segment += time.time() - t0
        return results


def verify_against_stock(aligner, scorer, items, tol, tol_exact=1e-6):
    """Check that batching the windows and sharing the lpz left the score alone.

    The two departures from ``CTCSegmentation.__call__`` are not equally
    suspect, so they are not checked to the same standard.

    Sharing a column set across a span's text forms *cannot* change a score:
    ``get_lpz`` takes the log-softmax over the full vocabulary and selects
    columns afterwards, with no renormalisation, so the kept columns are
    bit-identical however many others are kept. In fp32 on one span the
    batched path must therefore equal the stock call **exactly**, and
    anything else is a bug -- a mis-renumbered blank or a ``ground_truth_mat``
    mapped through the wrong set would show up here and nowhere else.

    Pooling windows of different spans into one encoder batch is a different
    matter under bf16 autocast, where kernels are not batch-invariant. That
    arm gets a real tolerance, and what it measures is numerical noise rather
    than correctness.
    """
    cuda = aligner.device.startswith("cuda")
    rows = []
    for name, texts, speech in items:
        cleaned = [" ".join(str(t).split()) for t in texts]
        scorer.autocast = False
        ours_fp32 = scorer.score([(name, cleaned, speech)])[0]
        scorer.autocast = True
        ours_amp = scorer.score([(name, cleaned, speech)])[0]
        # every form against its own stock call, not just the first: a
        # mis-renumbered blank can look right on one of them
        for i, t in enumerate(cleaned):
            if ours_fp32[i] is None or ours_amp[i] is None:
                continue
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=cuda):
                stock_amp = aligner(speech, f"{name} {t}").segments[0][2]
            stock_fp32 = aligner(speech, f"{name} {t}").segments[0][2]
            rows.append({"seg_id": name, "form": i,
                         "batched_fp32": ours_fp32[i][0],
                         "batched_autocast": ours_amp[i][0],
                         "stock_fp32": stock_fp32, "stock_autocast": stock_amp})
    if not rows:
        raise SystemExit("--verify found no span it could score")
    d_exact = max(abs(r["batched_fp32"] - r["stock_fp32"]) for r in rows)
    d_amp = max(abs(r["batched_autocast"] - r["stock_autocast"]) for r in rows)
    out = {
        "spans": len({r["seg_id"] for r in rows}),
        "comparisons": len(rows),
        "tolerance_fp32": tol_exact,
        "tolerance_autocast": tol,
        "max_diff_fp32": d_exact,
        "max_diff_autocast": d_amp,
        "passed_fp32": bool(d_exact <= tol_exact),
        "passed_autocast": bool(d_amp <= tol),
        "rows": rows,
    }
    out["passed"] = out["passed_fp32"] and out["passed_autocast"]
    logging.info("VERIFY " + json.dumps({k: v for k, v in out.items() if k != "rows"}))
    if not out["passed_fp32"]:
        raise SystemExit(
            f"shared-lpz path differs from CTCSegmentation in fp32 by "
            f"{d_exact:.3e} > {tol_exact:.0e}: this is a correctness bug, not noise"
        )
    if not out["passed_autocast"]:
        raise SystemExit(
            f"batched autocast path differs from CTCSegmentation by "
            f"{d_amp:.4f} > {tol}"
        )
    # the check is not part of the run it measures
    scorer.t_prepare = scorer.t_posteriors = scorer.t_segment = 0.0
    return out


def main():
    args = get_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    stem = args.name or args.spans.name.split(".")[0]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    events, n_rows = load_spans(args.spans, args.max_segments)
    logging.info(f"{stem}: {n_rows:,} spans over {len(events):,} events")

    aligner = CTCSegmentation(
        **ModelDownloader().download_and_unpack(args.aligner),
        fs=FS,
        ngpu=1,
        batch_size=args.batch_buffers,
        kaldi_style_text=True,
        time_stamps="auto",
        lang_sym=f"<{args.lang_sym}>",
        task_sym="<asr>",
        # the thresholds this score is compared against were set at 2; the
        # class default is 4, which would cut 22-s windows instead of 26-s
        context_len_in_secs=args.context_len,
    )
    assert aligner.context_len_in_secs == args.context_len
    scorer = BatchedScorer(aligner, args.batch_buffers, args.lpz_chunk)
    logging.info(
        f"windows {scorer.buffer_len_sec}s, context {scorer.context_sec}s, "
        f"chunk {scorer.chunk_sec}s, one window for a span under {scorer.chunk_sec}s"
    )

    fields = [args.text_field] + ([args.also_score] if args.also_score else [])

    verification = None
    if args.verify:
        event, year, rows = events[0]
        spans, _ = read_event(args.voxpopuli, args.lang, event, year,
                              rows[:args.verify], args.read_mode)
        verification = verify_against_stock(
            aligner, scorer,
            [(r["seg_id"], [r[f] or r["tn"] for f in fields], sp)
             for r, sp in zip(rows, spans) if len(sp)],
            args.verify_tol,
            args.verify_tol_fp32,
        )
        verification["fields"] = fields
    stats = collections.Counter()
    timings = collections.defaultdict(float)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    t_start = time.time()

    q = queue.Queue(maxsize=args.prefetch)
    t = threading.Thread(
        target=reader_thread,
        args=(q, args.voxpopuli, args.lang, events, args.read_mode, args.prefetch),
        daemon=True,
    )
    t.start()

    tmp = args.out_dir / f".{stem}.jsonl.gz.tmp"
    out = gzip.open(tmp, "wt", encoding="utf-8")
    audio_sec = 0.0
    window_total = 0

    # one entry per span: every text form of it is aligned against the one
    # lpz that entry produces
    batch = []
    batch_windows = 0
    scored = collections.defaultdict(dict)

    def run_batch():
        nonlocal batch, batch_windows, window_total
        if not batch:
            return
        t0 = time.time()
        res = scorer.score([(r["seg_id"], [r[f] or r["tn"] for f in fields], sp)
                            for r, sp in batch])
        timings["gpu"] += time.time() - t0
        for (row, _), per_field in zip(batch, res):
            for field, one in zip(fields, per_field):
                scored[row["seg_id"]][field] = one
        window_total += batch_windows
        batch = []
        batch_windows = 0

    def emit(row):
        rec = {
            "seg_id": row["seg_id"],
            "event": row["event"],
            "segno": row["segno"],
            "start": row["start"],
            "end": row["end"],
            "duration": row["end"] - row["start"],
            "high_quality": row["high_quality"],
            "n_buffers": row.get("n_buffers"),
        }
        got = scored.pop(row["seg_id"], {})
        for field in fields:
            r = got.get(field)
            rec[f"conf_{field}"] = None if r is None else r[0]
            if r is None:
                stats[f"no_text_{field}"] += 1
        rec["n_chars_tn"] = len(row["tn"])
        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        stats["scored"] += 1

    while True:
        item = q.get()
        if item is None:
            break
        event, rows, spans, read_secs, err = item
        if err is not None:
            stats["events_failed"] += 1
            logging.error(f"{event}: {err}")
            continue
        timings["read"] += read_secs
        stats["events"] += 1
        stats["read_segments"] += len(rows)
        order = []
        for row, sp in zip(rows, spans):
            if len(sp) == 0:
                stats["empty_span"] += 1
                continue
            audio_sec += len(sp) / FS
            order.append(row)
            batch.append((row, sp))
            batch_windows += n_buffers(len(sp) / FS, scorer.buffer_len_sec,
                                       scorer.context_sec)
            if batch_windows >= args.accum * args.batch_buffers:
                run_batch()
        run_batch()
        for row in order:
            emit(row)

    run_batch()
    out.close()
    tmp.rename(args.out_dir / f"{stem}.jsonl.gz")

    wall = time.time() - t_start
    mine = resource.getrusage(resource.RUSAGE_SELF)
    audio_hours = audio_sec / 3600.0
    summary = {
        "shard": stem,
        "lang": args.lang,
        "lang_sym": args.lang_sym,
        "aligner": args.aligner,
        "gpu": gpu_name,
        "fields": fields,
        "read_mode": args.read_mode,
        "batch_buffers": args.batch_buffers,
        "lpz_chunk": args.lpz_chunk,
        "context_len_sec": scorer.context_sec,
        "buffer_len_sec": scorer.buffer_len_sec,
        "counts": dict(stats),
        "audio_hours": audio_hours,
        "windows": window_total,
        "windows_per_segment": window_total / max(1, stats["scored"]),
        # a window is encoded once no matter how many text forms read it, so
        # the per-window rate below is independent of how many were scored
        "encoder_passes_per_window": 1,
        "wall_s": wall,
        "gpu_s": timings["gpu"],
        "read_s": timings["read"],
        "cpu_s": mine.ru_utime + mine.ru_stime,
        "peak_rss_mb": mine.ru_maxrss / 1024,
        # The budget is made of windows, not audio hours. Windows are what the
        # encoder consumes, granary_spans.py counts them exactly for the whole
        # leaf, and each is encoded once however many text forms read it.
        "prepare_s": scorer.t_prepare,
        "posteriors_s": scorer.t_posteriors,
        "segment_s": scorer.t_segment,
        "gpu_s_per_window": timings["gpu"] / max(1, window_total),
        "posteriors_s_per_window": scorer.t_posteriors / max(1, window_total),
        "wall_s_per_window": wall / max(1, window_total),
        "wall_s_per_audio_hour": wall / max(1e-9, audio_hours),
        "gpu_s_per_audio_hour": timings["gpu"] / max(1e-9, audio_hours),
        "read_ms_per_segment": 1000 * timings["read"] / max(1, stats["read_segments"]),
        "verification": verification,
    }
    (args.out_dir / f"{stem}.stats.json").write_text(json.dumps(summary, indent=1))
    logging.info(json.dumps(summary))
    print("SCORE DONE", flush=True)


if __name__ == "__main__":
    main()
