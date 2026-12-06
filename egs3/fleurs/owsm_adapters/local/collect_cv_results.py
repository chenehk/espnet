"""Table of FLEURS test vs clean Common Voice WER for every run decoded by run_decode_cv.sbatch.

  python ../local/collect_cv_results.py --exp exp --out exp/cv_clean_results.tsv   (from recipe/)
F2 FLEURS numbers are read from ../recipe_hkim41/exp.
"""
import argparse
import json
import re
from pathlib import Path

WER = "espnet3.systems.asr.metrics.wer.WER"
CER = "espnet3.systems.asr.metrics.cer.CER"
LANGS = ["ga_ie", "da_dk", "mn_mn", "ar_eg"]


def score(path: Path):
    if not path.is_file():
        return None, None
    d = json.loads(path.read_text())
    return d[WER]["test"]["WER"], d[CER]["test"]["CER"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="exp", type=Path)
    ap.add_argument("--hkim41_exp", default="../recipe_hkim41/exp", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    rows = []
    for cv in sorted(a.exp.glob("owsm_v4_base_fleurs_*/*_cvclean/metrics.json")):
        run, infer = cv.parent.parent.name, cv.parent.name[: -len("_cvclean")]
        tag = run[len("owsm_v4_base_fleurs_"):]
        m = re.fullmatch(r"inference_adapter_(\w\w\w?_\w\w)", infer)
        if m:  # shared adapter: one run, one decode per language
            lang, method = m.group(1), tag.split("_", 1)[1] if "_" in tag else tag
            method = "shared_" + tag.split("_adapter_", 1)[1]
        else:
            lang = next((l for l in LANGS + ["mt_mt"] if tag.startswith(l)), None)
            if lang is None:
                continue
            method = tag[len(lang):].lstrip("_") or "pretrained"
        root = a.hkim41_exp if method.startswith("partial_") else a.exp
        fleurs = score(root / run / infer / "metrics.json")
        rows.append((lang, method, *fleurs, *score(cv)))

    rows.sort(key=lambda r: (r[0], r[1]))
    head = "lang\tmethod\tfleurs_wer\tfleurs_cer\tcv_wer\tcv_cer"
    lines = [head] + ["\t".join("" if v is None else str(v) for v in r) for r in rows]
    if a.out:
        a.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
