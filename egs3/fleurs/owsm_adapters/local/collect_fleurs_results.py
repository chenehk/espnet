"""Collect per-language pretrained-OWSM FLEURS scores into one tsv, sorted by the primary metric.

Primary metric: space-free CER for scripts written without word spaces, WER otherwise.
"""

import argparse
import csv
import json
from pathlib import Path

UNSEGMENTED = {"cmn_hans_cn", "yue_hant_hk", "ja_jp", "th_th", "lo_la", "my_mm", "km_kh"}


def hours(tsv):
    with open(tsv, newline="") as f:
        return sum(int(r[5]) for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)) / 16000 / 3600


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp", default="/work/hdd/bjdh/sjin2/proj/recipe/exp")
    p.add_argument("--fleurs", default="/work/hdd/bjdh/sjin2/proj/data/fleurs")
    p.add_argument("--infer_name", default="inference_pretrained")
    p.add_argument("--exp_suffix", default="",
                   help="run suffix after the language, e.g. _fullft or _partial_enc2")
    p.add_argument("--out", default="/work/hdd/bjdh/sjin2/proj/recipe/exp/fleurs_pretrained_results.tsv")
    args = p.parse_args()

    fleurs = Path(args.fleurs)
    lang_map = dict(l.rstrip("\n").split("\t") for l in list(open(fleurs / "lang_map.tsv"))[1:])
    rows, missing = [], []
    for lang, tok in sorted(lang_map.items()):
        mj = Path(args.exp) / f"owsm_v4_base_fleurs_{lang}{args.exp_suffix}" / args.infer_name / "metrics.json"
        if not mj.is_file():
            missing.append(lang)
            continue
        m = {k: v for d in json.load(open(mj)).values() for k, v in d["test"].items()}
        d = fleurs / "data" / lang
        primary = "CER_nospace" if lang in UNSEGMENTED else "WER"
        rows.append({
            "fleurs_lang": lang, "owsm_lang": tok,
            "test_utts": sum(1 for _ in open(d / "test.tsv")),
            "train_h": round(hours(d / "train.tsv"), 2), "test_h": round(hours(d / "test.tsv"), 2),
            "WER": m.get("WER"), "CER": m.get("CER"), "CER_nospace": m.get("CER_nospace"),
            "primary_metric": primary, "primary": m.get(primary),
        })
    rows.sort(key=lambda r: -(r["primary"] if r["primary"] is not None else -1))
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(f"collected {len(rows)} languages -> {args.out}")
    if missing:
        print(f"missing {len(missing)}: {' '.join(missing)}")


if __name__ == "__main__":
    main()
