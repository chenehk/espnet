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

The speech predictions are OWSM v4 102M's from pass 1, or with --speech_lid
frontia those of Frontia LID in lid_frontia.jsonl.gz beside them. With
--speech_lid or1 the speech check passes when the label is the top-1 of either
of the two, whatever --speech_topk. By default
the quantile is over the segments that pass LID; with --threshold_topk K it is
over the segments of the utterances whose label is in the speech top K
instead, so that admitting a wider top k does not also loosen the threshold.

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

NOT_IN_TOP = 99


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
        "--speech_lid",
        choices=("owsm", "frontia", "or1"),
        default="owsm",
        help="frontia reads lid_frontia.jsonl.gz, written by a separate scoring pass",
    )
    parser.add_argument(
        "--threshold_topk",
        type=int,
        default=None,
        help="Take the quantile over utterances with the label in the speech "
        "top K (speech check always applied) rather than over those passing LID",
    )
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


def lid_rows(shard_dir, ok, speech_lid):
    """``(utt_id, text passes, rank of the label in the speech top)`` for each
    utterance of a shard; the rank is NOT_IN_TOP when the label is absent."""
    speech = None
    if speech_lid in ("frontia", "or1"):
        if not (shard_dir / "FRONTIA_DONE").exists():
            raise RuntimeError(f"{shard_dir} has no Frontia scores")
        speech = {r["utt_id"]: r["top"] for r in read_jsonl(shard_dir / "lid_frontia.jsonl.gz")}
    for row in read_jsonl(shard_dir / "lid.jsonl.gz"):
        text = to_iso3(row["text_pred"])
        prev = row["prev_text_pred"]
        prev = text if prev == "<na>" else to_iso3(prev)
        owsm_top = row.get("speech_top", [row["speech_pred"]])
        if speech_lid == "or1":
            top1 = [t[0] for t in (owsm_top, speech.get(row["utt_id"], [])) if t]
            rank = 0 if any(to_iso3(p) in ok for p in top1) else NOT_IN_TOP
        else:
            top = owsm_top if speech is None else speech.get(row["utt_id"], [])
            rank = next((i for i, p in enumerate(top) if to_iso3(p) in ok), NOT_IN_TOP)
        yield row["utt_id"], text in ok and prev in ok, rank


def lid_passed(shard_dir, ok, speech_lid, k, use_speech, threshold_k):
    """Ids of the shard's utterances that pass the LID filter, and of those in
    the threshold pool (the same set unless threshold_k is given)."""
    passed, pool = set(), set()
    for utt_id, text_ok, rank in lid_rows(shard_dir, ok, speech_lid):
        if text_ok and (rank < k or not use_speech):
            passed.add(utt_id)
        if text_ok and threshold_k is not None and rank < threshold_k:
            pool.add(utt_id)
    return passed, (pool if threshold_k is not None else passed)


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
        for _, text_ok, rank in lid_rows(d, ok, args.speech_lid):
            text_ok_n += text_ok
            speech_ok_n += text_ok and rank < args.speech_topk
    speech_recall = speech_ok_n / text_ok_n if text_ok_n else 0.0
    use_speech = speech_recall >= args.min_speech_recall
    logging.info(
        f"{args.lang}: label in {args.speech_lid} speech top {args.speech_topk} for "
        f"{speech_recall:.1%} of {text_ok_n} text-verified utterances; "
        f"speech check {'on' if use_speech else 'off'}"
    )

    hours = dict(longform=0.0, lid=0.0, score=0.0)
    counts = dict(longform=0, lid=0, score=0)
    confidences = []
    for d in done:
        passed, pool = lid_passed(
            d, ok, args.speech_lid, args.speech_topk, use_speech, args.threshold_topk
        )
        for u in read_jsonl(d / "all_data.jsonl.gz"):
            dur = (u["end_time"] - u["start_time"]) / 3600
            hours["longform"] += dur
            counts["longform"] += 1
            if u["utt_id"] in passed:
                hours["lid"] += dur
                counts["lid"] += 1
            if u["utt_id"] in pool:
                confidences.append(np.asarray(u["confidences"], dtype=np.float32))
    if not confidences:
        sys.exit(f"no {args.lang} utterance passed LID")
    threshold = float(np.quantile(np.concatenate(confidences), args.quantile))
    n_segments = sum(len(c) for c in confidences)
    del confidences
    logging.info(f"{args.lang}: {n_segments} segments, threshold {threshold:.4f}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for d in done:
        passed, _ = lid_passed(
            d, ok, args.speech_lid, args.speech_topk, use_speech, args.threshold_topk
        )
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
        "speech_lid": args.speech_lid,
        "speech_topk": args.speech_topk,
        "speech_recall": speech_recall,
        "speech_check": use_speech,
        "threshold_topk": args.threshold_topk,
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
