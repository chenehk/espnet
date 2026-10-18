"""Filters of cleaning YODAS v3, for one language over all of its shards.

The same two filters as filter_lid.py and filter_score.py for YODAS2:

    LID     keep a long-form utterance if its text and its previous text are
            predicted as the labelled language, and the label is among the
            top --speech_topk speech predictions. The speech check is left
            out for a language whose label is in the speech top k for fewer
            than --min_speech_recall of the utterances whose text passes:
            OWSM's own LID cannot identify languages it barely saw in
            training (Afrikaans comes out as Dutch).
    score   among those, keep it if every one of its segments has a CTC
            confidence at or above the language's 10% quantile

The quantile is over all segments of the language, so this reads every shard
of pass 1 twice, once for the threshold and once to write, and holds only the
confidences in memory rather than the utterances.

Writes <out_dir>/<shard>.jsonl.gz with the kept utterances in the format of
all_data, and <out_dir>/summary.json with the threshold and hours per stage.
"""

import argparse
import gzip
import json
import logging
import sys
from pathlib import Path

import numpy as np
from utils import TO_ISO_LANGUAGE_CODE
from yodas3_langs import accepted, to_iso3


def get_parser():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--lang", required=True, help="YODAS language, e.g. en")
    parser.add_argument(
        "--pass1_dir", type=Path, required=True, help="pass 1 output of the language"
    )
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--quantile", type=float, default=0.10)
    parser.add_argument("--speech_topk", type=int, default=3)
    parser.add_argument("--min_speech_recall", type=float, default=0.5)
    parser.add_argument(
        "--allow_incomplete",
        action="store_true",
        help="Filter with the shards that finished; the threshold then "
        "depends on which did",
    )
    return parser


def read_jsonl(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def lid_rows(shard_dir, ok, k):
    """``(utt_id, text passes, speech passes)`` for each utterance of a shard."""
    for row in read_jsonl(shard_dir / "lid.jsonl.gz"):
        text = to_iso3(row["text_pred"])
        prev = row["prev_text_pred"]
        prev = text if prev == "<na>" else to_iso3(prev)
        speech = row.get("speech_top", [row["speech_pred"]])[:k]
        yield (
            row["utt_id"],
            text in ok and prev in ok,
            any(to_iso3(p) in ok for p in speech),
        )


def lid_passed(shard_dir, ok, k, use_speech):
    """Ids of the shard's utterances that pass the LID filter."""
    return {
        utt_id
        for utt_id, text_ok, speech_ok in lid_rows(shard_dir, ok, k)
        if text_ok and (speech_ok or not use_speech)
    }


def main():
    args = get_parser().parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    ok = accepted(TO_ISO_LANGUAGE_CODE[args.lang])

    shard_dirs = sorted(d for d in args.pass1_dir.iterdir() if d.is_dir())
    done = [d for d in shard_dirs if (d / "DONE").exists()]
    missing = [d.name for d in shard_dirs if d not in done]
    if missing and not args.allow_incomplete:
        sys.exit(f"{len(missing)} shards of {args.lang} have no DONE: {missing[:10]}")
    if not done:
        sys.exit(f"no finished shards in {args.pass1_dir}")

    text_ok_n = speech_ok_n = 0
    for d in done:
        for _, text_ok, speech_ok in lid_rows(d, ok, args.speech_topk):
            text_ok_n += text_ok
            speech_ok_n += text_ok and speech_ok
    speech_recall = speech_ok_n / text_ok_n if text_ok_n else 0.0
    use_speech = speech_recall >= args.min_speech_recall
    logging.info(
        f"{args.lang}: label in speech top {args.speech_topk} for "
        f"{speech_recall:.1%} of {text_ok_n} text-verified utterances; "
        f"speech check {'on' if use_speech else 'off'}"
    )

    hours = dict(longform=0.0, lid=0.0, score=0.0)
    counts = dict(longform=0, lid=0, score=0)
    confidences = []
    for d in done:
        passed = lid_passed(d, ok, args.speech_topk, use_speech)
        for u in read_jsonl(d / "all_data.jsonl.gz"):
            dur = (u["end_time"] - u["start_time"]) / 3600
            hours["longform"] += dur
            counts["longform"] += 1
            if u["utt_id"] in passed:
                hours["lid"] += dur
                counts["lid"] += 1
                confidences.append(np.asarray(u["confidences"], dtype=np.float32))
    if not confidences:
        sys.exit(f"no {args.lang} utterance passed LID")
    threshold = float(np.quantile(np.concatenate(confidences), args.quantile))
    n_segments = sum(len(c) for c in confidences)
    del confidences
    logging.info(f"{args.lang}: {n_segments} segments, threshold {threshold:.4f}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for d in done:
        passed = lid_passed(d, ok, args.speech_topk, use_speech)
        tmp = args.out_dir / f".{d.name}.jsonl.gz.tmp"
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            for u in read_jsonl(d / "all_data.jsonl.gz"):
                if u["utt_id"] in passed and min(u["confidences"]) >= threshold:
                    f.write(json.dumps(u, ensure_ascii=False) + "\n")
                    hours["score"] += (u["end_time"] - u["start_time"]) / 3600
                    counts["score"] += 1
        tmp.rename(args.out_dir / f"{d.name}.jsonl.gz")

    summary = {
        "lang": args.lang,
        "accepted": sorted(ok),
        "speech_topk": args.speech_topk,
        "speech_recall": speech_recall,
        "speech_check": use_speech,
        "quantile": args.quantile,
        "threshold": threshold,
        "n_segments": n_segments,
        "shards": len(done),
        "missing_shards": missing,
        "hours": hours,
        "utterances": counts,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    logging.info(json.dumps(summary))


if __name__ == "__main__":
    main()
