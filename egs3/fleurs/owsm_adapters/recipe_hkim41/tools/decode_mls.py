#!/usr/bin/env python3
"""Decode one MLS test set with pretrained OWSM and score it (Phase 0 reproduction).

Target: OWSM v4 base, MLS test, greedy, WER (arXiv 2506.00338, Table 6). The paper does
not name its text normalizer, so the result is scored under every normalizer in
``tools/textnorm.py``.

    python tools/decode_mls.py --mls_dir /…/mls/mls_dutch --owsm_lang nld --out_dir exp/mls_repro/nld

Writes ``<out_dir>/hyp.tsv`` (utt_id, hyp, ref; appended per utterance, so a rerun resumes
where a killed job stopped) and ``<out_dir>/metrics.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from pathlib import Path

import soundfile as sf

from src.inference import best_text, load_speech2text
from tools.textnorm import score


def read_transcripts(mls_dir: Path) -> list[tuple[str, Path, str]]:
    items = []
    for line in (mls_dir / "test/transcripts.txt").read_text(encoding="utf-8").splitlines():
        utt, text = line.split("\t", 1)
        spk, book, _ = utt.split("_")
        items.append((utt, mls_dir / "test/audio" / spk / book / f"{utt}.flac", text))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mls_dir", type=Path, required=True)
    ap.add_argument("--owsm_lang", required=True, help="ISO 639-3 code without brackets, e.g. nld")
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--model_tag", default="espnet/owsm_v4_base_102M")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--beam_size", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="decode only the first N utterances")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    items = read_transcripts(a.mls_dir)
    if a.limit:
        items = items[: a.limit]
    a.out_dir.mkdir(parents=True, exist_ok=True)
    hyp_path = a.out_dir / "hyp.tsv"
    done = {}
    if hyp_path.exists():
        with open(hyp_path, encoding="utf-8", newline="") as f:
            done = {r[0]: r[1] for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)}

    model = load_speech2text(
        model_tag=a.model_tag, lang_sym=f"<{a.owsm_lang}>", task_sym="<asr>",
        device=a.device, beam_size=a.beam_size,
    )
    t0, n_new = time.time(), 0
    with open(hyp_path, "a", encoding="utf-8", newline="") as f:
        for utt, wav, ref in items:
            if utt in done:
                continue
            speech, rate = sf.read(str(wav), dtype="float32")
            if rate != 16000:
                raise ValueError(f"{wav}: {rate} Hz")
            hyp = " ".join(best_text(model(speech)).split())  # no tabs/newlines in the tsv
            f.write(f"{utt}\t{hyp}\t{ref}\n")
            f.flush()
            done[utt] = hyp
            n_new += 1
            if n_new % 200 == 0:
                logging.info("%d/%d decoded", len(done), len(items))
    refs = [r for _, _, r in items]
    hyps = [done[u] for u, _, _ in items]
    metrics = {
        "model_tag": a.model_tag, "lang_sym": f"<{a.owsm_lang}>", "beam_size": a.beam_size,
        "mls_dir": str(a.mls_dir), "n_utts": len(items), "limit": a.limit,
        "decode_seconds_this_run": round(time.time() - t0, 1),
        "scores": score(refs, hyps, english=a.owsm_lang == "eng"),
    }
    (a.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(json.dumps(metrics["scores"], indent=2))


if __name__ == "__main__":
    main()
