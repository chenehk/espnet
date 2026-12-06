#!/usr/bin/env python3
"""Language identification with OWSM on FLEURS test (Phase 0 reproduction, Phase 4 routing).

Target: OWSM v4 base FLEURS LID accuracy 80.1% (arXiv 2506.00338, Table 5). Gold labels are
the OWSM tokens OWSM itself trained FLEURS with (``data/fleurs/lang_map.tsv``), so quirks
such as ``ms_my -> <mas>`` count as correct when the model follows them.

    python tools/fleurs_lid.py --langs ar_eg mt_mt --out_dir exp/fleurs_lid

Per language writes ``<out_dir>/<lang>.tsv`` (idx, gold, top-5 predictions with
probabilities); a language whose tsv already has every row is skipped, so reruns resume.
``tools/fleurs_lid.py --summarize --out_dir …`` prints overall / per-language accuracy.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path

from dataset.dataset import FLEURSDataset
from espnet2.bin.s2t_inference_language import Speech2Language

PROJ = Path(__file__).resolve().parents[2]


def lang_map() -> dict[str, str]:
    rows = (PROJ / "data/fleurs/lang_map.tsv").read_text().splitlines()
    return {l: f"<{t}>" for l, t in (r.split("\t") for r in rows if r.strip())}


def run(a):
    gold_map = lang_map()
    model = Speech2Language.from_pretrained(model_tag=a.model_tag, device=a.device, nbest=5)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for lang in a.langs:
        ds = FLEURSDataset(split="test", lang=lang, corpus_dir=PROJ / "data/fleurs")
        out = a.out_dir / f"{lang}.tsv"
        if out.exists() and sum(1 for _ in open(out)) == len(ds) + 1:
            logging.info("%s: complete, skipping", lang)
            continue
        with open(out, "w", encoding="utf-8") as f:
            f.write("idx\tgold\tpred\tprob\ttop5\n")
            for i in range(min(len(ds), a.limit) if a.limit else len(ds)):
                res = model(ds[i]["speech"])
                top5 = ",".join(f"{t}:{p:.3f}" for t, p in res)
                f.write(f"{i}\t{gold_map[lang]}\t{res[0][0]}\t{res[0][1]:.4f}\t{top5}\n")
        logging.info("%s: %d utts", lang, len(ds))


def summarize(out_dir: Path):
    per, n_all, c_all = {}, 0, 0
    for p in sorted(out_dir.glob("*.tsv")):
        rows = list(csv.DictReader(open(p, encoding="utf-8"), delimiter="\t"))
        c = sum(r["gold"] == r["pred"] for r in rows)
        per[p.stem] = {"n": len(rows), "acc": round(100 * c / max(len(rows), 1), 2),
                       "top_confusion": _top_confusion(rows)}
        n_all, c_all = n_all + len(rows), c_all + c
    summary = {
        "n_langs": len(per), "n_utts": n_all,
        "utt_accuracy": round(100 * c_all / max(n_all, 1), 2),
        "macro_accuracy": round(sum(v["acc"] for v in per.values()) / max(len(per), 1), 2),
        "per_lang": per,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "per_lang"}, indent=2))


def _top_confusion(rows):
    wrong = {}
    for r in rows:
        if r["gold"] != r["pred"]:
            wrong[r["pred"]] = wrong.get(r["pred"], 0) + 1
    return max(wrong, key=wrong.get) if wrong else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="*", default=[])
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--model_tag", default="espnet/owsm_v4_base_102M")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N utts per language")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    summarize(a.out_dir) if a.summarize else run(a)


if __name__ == "__main__":
    main()
