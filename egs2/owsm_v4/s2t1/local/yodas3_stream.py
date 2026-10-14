"""Pass 1 of cleaning YODAS v3: align and run LID on one shard, keeping only
metadata.

The shard tar is streamed from the Hugging Face Hub and decoded in memory, so
no audio is written. For every recording with a transcript this runs the
steps of OWSM v4's YODAS2 cleaning up to the filters:

    CTC resegmentation      ctc_seg.py
    long-form grouping      get_longform_from_reseg.py
    speech and text LID     lid.py, with the models chosen by yodas3_langs

and writes, under --out_dir:

    all_data.jsonl.gz   long-form utterances, as get_longform_from_reseg.py
    lid.jsonl.gz        raw LID predictions per long-form utterance
    recordings.jsonl    one line per recording: duration, status, timings
    stats.json          shard totals
    DONE                written last; a shard without it is incomplete

The filters (yodas3_filter.py) need every shard of a language, so they run
after this pass.
"""

import argparse
import gzip
import json
import logging
import queue
import re
import resource
import sys
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import chinese_converter
import fasttext
import torch
from ctc_seg import CTCSegmentation, clean_text, owsm_langs
from espnet_model_zoo.downloader import ModelDownloader
from lid import lid_fasttext, lid_speechbrain_batched
from speechbrain.inference.classifiers import EncoderClassifier
from transformers import (
    AutoConfig,
    AutoFeatureExtractor,
    Wav2Vec2ForSequenceClassification,
)
from utils import TO_ISO_LANGUAGE_CODE, Utterance, generate_long_utterances
from yodas3_io import FS, ResumableReader, decode, hub_headers, shard_url
from yodas3_langs import owsm_token, owsm_tokens, route

from espnet2.bin.s2t_inference_language import Speech2Language
from espnet2.legacy.nets.pytorch_backend.nets_utils import pad_list


def get_parser():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--lang", required=True, help="YODAS language, e.g. en")
    parser.add_argument("--shard", required=True, help="Shard name, e.g. 0000")
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--lid176", type=Path, required=True)
    parser.add_argument("--glotlid", type=Path, required=True)
    parser.add_argument("--speechbrain_dir", type=Path, required=True)
    parser.add_argument("--aligner", default="espnet/owsm_ctc_v4_1B")
    parser.add_argument("--mms_lid", default="facebook/mms-lid-4017")
    parser.add_argument("--owsm_lid", default="espnet/owsm_v4_medium_1B")
    parser.add_argument(
        "--max_rec_hours",
        type=float,
        default=12,
        help="Skip longer recordings; alignment takes about 3 GB of RAM per hour",
    )
    parser.add_argument("--decoders", type=int, default=8)
    parser.add_argument("--prefetch", type=int, default=6)
    parser.add_argument("--lid_batch", type=int, default=32)
    parser.add_argument(
        "--max_fail_frac",
        type=float,
        default=0.05,
        help="Exit non-zero, without DONE, if more recordings than this fail",
    )
    return parser


# Formatting tags of subtitle formats, e.g. <b>...</b>, and a literal <unk>
_MARKUP = re.compile(r"</?(?:b|i|u|s|c|v|font|span|ruby|rt|br)\b[^<>]*>|<unk>", re.I)


def strip_markup(text: str) -> str:
    return _MARKUP.sub(" ", text)


# Han, kana and CJK punctuation; Hangul is left out, as Korean is spaced
_CJK = "\u3000-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef"
_CJK_SPACE = re.compile(f"(?<=[{_CJK}]) +(?=[{_CJK}])")


def join_cjk(text: str) -> str:
    """Remove spaces between CJK characters, which auto-generated subtitles
    put between every character but OWSM's Chinese and Japanese text has
    not."""
    return _CJK_SPACE.sub("", text)


def produce(args, url, headers, q, stats, stop):
    """Stream the tar and queue (id, metadata, future of decoded audio)."""
    pool = ThreadPoolExecutor(args.decoders)
    try:
        reader = ResumableReader(url, headers)
        stats["reader"] = reader
        meta, audio = {}, {}
        tar = tarfile.open(fileobj=reader, mode="r|")
        for member in tar:
            if stop.is_set():
                break
            if not member.isfile():
                continue
            stem, ext = member.name.rsplit(".", 1)
            data = tar.extractfile(member).read()
            if ext == "json":
                meta[stem] = json.loads(data)
            else:
                audio[stem] = data
            if stem in meta and stem in audio:
                m, a = meta.pop(stem), audio.pop(stem)
                if not m.get("transcript"):
                    q.put(("skip", stem, m, "no_transcript"))
                elif m["length"] > args.max_rec_hours * 3600:
                    q.put(("skip", stem, m, "too_long"))
                else:
                    q.put(("ok", stem, m, pool.submit(decode, a)))
        for stem in meta.keys() | audio.keys():
            q.put(("skip", stem, meta.get(stem, {}), "unpaired"))
    except Exception as e:
        stats["producer_error"] = repr(e)[:500]
        logging.error(f"producer failed: {e!r}")
    finally:
        pool.shutdown(wait=False)
        q.put(None)


def main():
    args = get_parser().parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    t_start = time.time()
    iso = TO_ISO_LANGUAGE_CODE[args.lang]
    if not owsm_tokens(iso) <= set(owsm_langs):
        sys.exit(f"{args.lang} ({iso}) has no OWSM language token")

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "DONE").unlink(missing_ok=True)

    url, headers = shard_url(args.lang, args.shard), hub_headers()

    stats = {"lang": args.lang, "iso": iso, "shard": args.shard}
    q, stop = queue.Queue(maxsize=args.prefetch), threading.Event()
    producer = threading.Thread(
        target=produce, args=(args, url, headers, q, stats, stop), daemon=True
    )
    producer.start()

    aligner = CTCSegmentation(
        **ModelDownloader().download_and_unpack(args.aligner),
        fs=FS,
        ngpu=1,
        batch_size=32,
        kaldi_style_text=True,
        time_stamps="auto",
        lang_sym=f"<{owsm_token(iso, '')}>",
        task_sym="<asr>",
        context_len_in_secs=2,
    )
    speechbrain = EncoderClassifier.from_hparams(
        source="speechbrain/lang-id-voxlingua107-ecapa",
        savedir=str(args.speechbrain_dir),
        run_opts={"device": "cuda"},
    )
    lid176 = fasttext.load_model(str(args.lid176))
    sb_labels = speechbrain.hparams.label_encoder.lab2ind.keys()
    mms_labels = AutoConfig.from_pretrained(args.mms_lid).id2label.values()
    models = route(iso, sb_labels, mms_labels, lid176.get_labels())
    stats["route"] = models
    logging.info(f"{args.lang} -> {sorted(owsm_tokens(iso))}, LID by {models}")
    if models["speech"] == "mms":
        mms_fe = AutoFeatureExtractor.from_pretrained(args.mms_lid)
        mms = Wav2Vec2ForSequenceClassification.from_pretrained(args.mms_lid)
        mms = mms.cuda().eval()
    if models["speech"] == "owsm":
        owsm_lid = Speech2Language.from_pretrained(args.owsm_lid, device="cuda")
    text_lid = (
        lid176 if models["text"] == "lid176" else fasttext.load_model(str(args.glotlid))
    )
    cleaners = [strip_markup]
    if args.lang == "zh":
        cleaners.append(chinese_converter.to_simplified)

    def speech_lid(wavs):
        if models["speech"] == "owsm":
            return [owsm_lid(w)[0][0] for w in wavs]
        if models["speech"] == "mms":
            inputs = mms_fe(
                wavs,
                sampling_rate=FS,
                padding=True,
                return_attention_mask=True,
                return_tensors="pt",
            ).to("cuda")
            with torch.no_grad():
                ids = mms(**inputs).logits.argmax(-1).tolist()
            return [mms.config.id2label[i] for i in ids]
        lens = torch.tensor([len(w) for w in wavs])
        batch = pad_list([torch.from_numpy(w.copy()) for w in wavs], 0.0)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            return lid_speechbrain_batched(speechbrain, batch, lens / lens.max())

    tmp = {
        name: out / f".{name}.tmp"
        for name in ("all_data.jsonl.gz", "lid.jsonl.gz", "recordings.jsonl")
    }
    f_long = gzip.open(tmp["all_data.jsonl.gz"], "wt", encoding="utf-8")
    f_lid = gzip.open(tmp["lid.jsonl.gz"], "wt", encoding="utf-8")
    f_rec = open(tmp["recordings.jsonl"], "w", encoding="utf-8")

    totals = dict(
        n_rec=0, n_ok=0, n_fail=0, n_skip=0, aligned_sec=0.0,
        longform_sec=0.0, n_long=0, align_wall=0.0, lid_wall=0.0,
    )
    while True:
        item = q.get()
        if item is None:
            break
        kind, stem, meta, payload = item
        totals["n_rec"] += 1
        rec = {"id": stem, "sec": meta.get("length")}
        if kind == "skip":
            totals["n_skip"] += 1
            rec["status"] = payload
            f_rec.write(json.dumps(rec) + "\n")
            continue

        kaldi_text, cleaned = "", []
        for i, seg in enumerate(meta["transcript"]):
            start = round(seg["start"] / 10)
            end = round((seg["start"] + seg["duration"]) / 10)
            text = str(seg["text"])
            for cleaner in cleaners:
                text = cleaner(text)
            text = join_cjk(clean_text(text))
            if text:
                kaldi_text += f"{stem}-{i:05d}-{start:08d}-{end:08d} {text}\n"
                cleaned.append(text)
        try:
            speech = payload.result()
            if not cleaned:
                raise ValueError("no text left after cleaning")
            token = owsm_token(iso, " ".join(cleaned))
            aligner.lang_sym = f"<{token}>"
            t = time.time()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                res = aligner(speech, kaldi_text)
            rec["align_wall"] = time.time() - t
        except Exception as e:
            # ctc_segmentation cannot align more tokens than frames; like
            # ctc_seg.py, skip such a recording rather than count it failed
            if isinstance(e, AssertionError) and "shorter than text" in str(e):
                totals["n_skip"] += 1
                rec["status"] = "text_longer_than_audio"
            else:
                totals["n_fail"] += 1
                rec.update(status="failed", error=repr(e)[:300])
            f_rec.write(json.dumps(rec, ensure_ascii=False) + "\n")
            continue

        wav_path = f"yodas3://{args.lang}/{args.shard}/{stem}"
        shorts = [
            Utterance(
                utt_id=utt_id,
                wav_id=stem,
                wav_path=wav_path,
                start_time=start,
                end_time=end,
                lang=f"<{token}>",
                task="<asr>",
                text=text,
                asr_text=text,
                confidence=conf,
            )
            for utt_id, (start, end, conf), text in zip(
                res.utt_ids, res.segments, cleaned
            )
        ]
        longs = generate_long_utterances(shorts)
        del res
        torch.cuda.empty_cache()

        t = time.time()
        for i in range(0, len(longs), args.lid_batch):
            batch = [
                (u, speech[int(u.start_time * FS) : int(u.end_time * FS)])
                for u in longs[i : i + args.lid_batch]
            ]
            batch = [(u, w) for u, w in batch if len(w) > 0]
            if not batch:
                continue
            preds = speech_lid([w for _, w in batch])
            for (u, _), speech_pred in zip(batch, preds):
                f_long.write(json.dumps(u.__dict__, ensure_ascii=False) + "\n")
                f_lid.write(
                    json.dumps(
                        {
                            "utt_id": u.utt_id,
                            "speech_pred": speech_pred,
                            "text_pred": lid_fasttext(text_lid, u.text),
                            "prev_text_pred": (
                                "<na>"
                                if u.prev_text == "<na>"
                                else lid_fasttext(text_lid, u.prev_text)
                            ),
                        }
                    )
                    + "\n"
                )
                totals["n_long"] += 1
                totals["longform_sec"] += u.end_time - u.start_time
        rec["lid_wall"] = time.time() - t
        rec["status"] = "ok"
        rec["n_long"] = len(longs)
        f_rec.write(json.dumps(rec) + "\n")
        totals["n_ok"] += 1
        totals["aligned_sec"] += len(speech) / FS
        totals["align_wall"] += rec["align_wall"]
        totals["lid_wall"] += rec["lid_wall"]

    for f in (f_long, f_lid, f_rec):
        f.close()
    producer.join(timeout=60)
    reader = stats.pop("reader", None)
    stats.update(totals)
    stats["reconnects"] = reader.reconnects if reader else None
    stats["wall"] = time.time() - t_start
    stats["max_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    logging.info(json.dumps(stats))

    attempted = totals["n_ok"] + totals["n_fail"]
    if "producer_error" in stats:
        sys.exit(f"stream failed: {stats['producer_error']}")
    if attempted and totals["n_fail"] / attempted > args.max_fail_frac:
        sys.exit(f"{totals['n_fail']} of {attempted} recordings failed")
    for name, path in tmp.items():
        path.rename(out / name)
    (out / "DONE").touch()


if __name__ == "__main__":
    main()
