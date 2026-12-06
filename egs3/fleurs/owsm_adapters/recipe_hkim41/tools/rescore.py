#!/usr/bin/env python3
"""Re-score existing decodes under several text normalizers (Phase 0: "fix the metric").

Reads ``hyp.scp`` / ``ref.scp`` (``<idx> <raw text>``, written by the recipe's infer
stage) from every given inference test directory and scores them with each normalizer
in ``tools/textnorm.py``. Nothing is re-decoded.

    python tools/rescore.py --out exp/rescore_normalizers.tsv \
        ../recipe/exp/owsm_v4_base_fleurs_*/inference_pretrained/test \
        exp/owsm_v4_base_fleurs_*_partial_*/inference_ft/test

Run name and FLEURS language are parsed from the path
(``owsm_v4_base_fleurs_<lang>[_<suffix>]/<inference name>/test``).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from tools.textnorm import score

_LANGS = Path(__file__).resolve().parents[2] / "data/fleurs/lang_map.tsv"


def read_scp(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, _, text = line.partition(" ")
        out[key] = text
    return out


def parse_run(test_dir: Path, langs: set[str]) -> tuple[str, str, str]:
    run_dir, infer_name = test_dir.parent.parent.name, test_dir.parent.name
    # longest FLEURS code that prefixes the run name (codes like cmn_hans_cn have 3 parts)
    stem = run_dir.removeprefix("owsm_v4_base_fleurs_")
    lang = max((l for l in langs if stem == l or stem.startswith(l + "_")), key=len)
    return run_dir, infer_name, lang


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("test_dirs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    langs = {l.split("\t")[0] for l in _LANGS.read_text().splitlines() if l.strip()}

    rows = []
    for d in sorted(a.test_dirs):
        if not (d / "hyp.scp").exists():
            continue
        run, infer_name, lang = parse_run(d, langs)
        hyp, ref = read_scp(d / "hyp.scp"), read_scp(d / "ref.scp")
        keys = sorted(ref, key=lambda k: int(k) if k.isdigit() else k)
        res = score([ref[k] for k in keys], [hyp.get(k, "") for k in keys], english=lang.startswith("en_"))
        for norm, m in res.items():
            rows.append({"run": run, "inference": infer_name, "fleurs_lang": lang,
                         "normalizer": norm, "WER": m["WER"], "CER": m["CER"], "n_utts": m["n_utts"]})
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {a.out}")


if __name__ == "__main__":
    main()
