#!/usr/bin/env python3
"""Per-language OWSM v4 training data that we can account for, joined to the B0 FLEURS errors.

OWSM v4 = OWSM v3(.1) data + cleaned YODAS (arXiv 2506.00338). Per-language hours are not
published for the v3 part, so this sums only the components whose hours are public:

  fleurs_h  FLEURS train hours (OWSM v3 trains on FLEURS train; from our pretrained-results tsv)
  cv13_h    Common Voice 13.0 `validHrs` (OWSM reads validated.tsv; Mozilla cv-dataset stats json)
  yodas_h   YODAS cleaned at theta_CTC=0.10 (espnet/yodas_owsmv4 dump/raw/yodas0.10/stats.txt)

`other_v3` lists further OWSM v3 corpora that cover the language but whose hours we do not
have (MLS, VoxPopuli, Babel, OpenSLR; English/Chinese/Japanese/Korean-only corpora are left
out), so `known_h` is a lower bound wherever `other_v3` is non-empty.

    python tools/owsm_train_hours.py --out exp/owsm_train_hours.tsv
"""
import argparse
import csv
import json
import re
from pathlib import Path

MLS = {"eng", "deu", "nld", "fra", "spa", "ita", "por", "pol"}
VOXPOPULI = {"eng", "deu", "fra", "spa", "pol", "ita", "ron", "hun", "ces", "nld", "fin", "hrv",
             "slk", "slv", "est", "lit"}


def babel_and_openslr(v3_local: Path) -> dict[str, set[str]]:
    out = {}
    for name in ("babel", "openslr"):
        text = (v3_local / f"prepare_{name}.sh").read_text()
        out[name] = set(re.findall(r"\]='([a-z]{3})'", text))
    return out


def main():
    ap = argparse.ArgumentParser()
    proj = Path(__file__).resolve().parents[2]
    ap.add_argument("--b0", type=Path, default=proj / "recipe/exp/fleurs_pretrained_results.tsv")
    ap.add_argument("--stats_dir", type=Path, default=Path(__file__).resolve().parents[1] / "data/owsm_stats")
    ap.add_argument("--v3_local", type=Path, default=proj / "espnet/egs2/owsm_v3/s2t1/local")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    yodas = {}
    for line in (a.stats_dir / "yodas_owsmv4_0.10_stats.txt").read_text().splitlines():
        m = re.match(r"^([a-z]{3}) -> \1: ([0-9.]+) hours", line)
        if m:
            yodas[m.group(1)] = float(m.group(2))
    cv_iso = dict(l.split() for l in (a.v3_local / "cv-iso-693-3.txt").read_text().splitlines() if l.strip())
    cv_locales = json.loads((a.stats_dir / "cv-corpus-13.0-2023-03-09.json").read_text())["locales"]
    cv13 = {}
    for loc, st in cv_locales.items():
        iso = cv_iso.get(loc)
        if iso and st.get("validHrs") is not None:
            cv13[iso] = cv13.get(iso, 0.0) + float(st["validHrs"])
    other = babel_and_openslr(a.v3_local)

    rows = []
    for r in csv.DictReader(open(a.b0), delimiter="\t"):
        tok = r["owsm_lang"]
        fl, cv, yo = float(r["train_h"]), cv13.get(tok, 0.0), yodas.get(tok, 0.0)
        o = [n for n, s in (("mls", MLS), ("voxpopuli", VOXPOPULI), ("babel", other["babel"]),
                            ("openslr", other["openslr"])) if tok in s]
        rows.append(dict(fleurs_lang=r["fleurs_lang"], owsm_lang=tok, fleurs_h=f"{fl:.2f}",
                         cv13_h=f"{cv:.2f}", yodas_h=f"{yo:.2f}", known_h=f"{fl + cv + yo:.2f}",
                         other_v3=",".join(o), b0_metric=r["primary_metric"], b0=r["primary"]))
    rows.sort(key=lambda x: float(x["known_h"]))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {a.out}")


if __name__ == "__main__":
    main()
