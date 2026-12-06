#!/usr/bin/env python3
"""Simulate LID-routed adaptation from existing decodes (Phase 4: "LID-routed adapters").

Routing rule: an utterance goes to the system fine-tuned for language L iff OWSM's own LID
(top-1, ``tools/fleurs_lid.py`` output) predicts L's token; otherwise the pretrained model (B0)
decodes it. Nothing is re-decoded — per-utterance hypotheses are taken from

- the system's decode of L's FLEURS test (``<run>/<infer>/test/hyp.scp``),
- the system's forgetting decodes ``<run>/inference_fgt_<lang>/test`` (F2 only), and
- B0's decodes ``<b0_root>/owsm_v4_base_fleurs_<lang>/inference_pretrained/test``.

Limitation: B0 fallback hypotheses were decoded with the *gold* language token, whereas a
deployed router would prompt B0 with the predicted one. This only affects the misrouted
utterances, whose fraction is reported (``target_routed``, ``fgt_misrouted``).

    python tools/lid_route.py --out exp/lid_route.tsv \
        exp/owsm_v4_base_fleurs_*_partial_*/inference_ft ../recipe/exp/*_fullft/inference_ft
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from tools.textnorm import score

PROJ = Path(__file__).resolve().parents[2]
FGT_LANGS = ("en_us", "es_419", "de_de")


def read_scp(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, _, text = line.partition(" ")
        out[key] = text
    return out


def read_lid(lid_dir: Path, lang: str) -> dict[str, str]:
    with open(lid_dir / f"{lang}.tsv", encoding="utf-8") as f:
        return {r["idx"]: r["pred"] for r in csv.DictReader(f, delimiter="\t")}


def wer(refs: dict[str, str], hyps: dict[str, str]) -> float:
    keys = sorted(refs, key=int)
    return score([refs[k] for k in keys], [hyps[k] for k in keys], english=False)["recipe"]["WER"]


def route(lid: dict[str, str], token: str, sys_hyp: dict | None, b0_hyp: dict) -> tuple[dict, int]:
    """Per-utterance choice between the adapted system and B0; returns (hyps, n_routed)."""
    routed = {k for k, p in lid.items() if p == token}
    if routed and sys_hyp is None:
        raise KeyError("utterances routed to a system without a decode")
    return {k: (sys_hyp[k] if k in routed else v) for k, v in b0_hyp.items()}, len(routed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("infer_dirs", nargs="+", type=Path, help="<run>/<inference name> dirs")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lid_dir", type=Path, default=Path("exp/fleurs_lid"))
    ap.add_argument("--b0_root", type=Path, default=PROJ / "recipe/exp")
    a = ap.parse_args()

    tokens = {}
    for row in (PROJ / "data/fleurs/lang_map.tsv").read_text().splitlines():
        if row.strip():
            lang, tok = row.split("\t")
            tokens[lang] = f"<{tok}>"

    def b0(lang):
        d = a.b0_root / f"owsm_v4_base_fleurs_{lang}/inference_pretrained/test"
        return read_scp(d / "ref.scp"), read_scp(d / "hyp.scp")

    b0_fgt = {el: b0(el) for el in FGT_LANGS}
    lid_fgt = {el: read_lid(a.lid_dir, el) for el in FGT_LANGS}
    rows = []
    for d in sorted(a.infer_dirs):
        test = d / "test"
        if not (test / "hyp.scp").exists():
            continue
        run = d.parent.name
        stem = run.removeprefix("owsm_v4_base_fleurs_")
        lang = max((l for l in tokens if stem.startswith(l + "_")), key=len)
        ref, sys_hyp = read_scp(test / "ref.scp"), read_scp(test / "hyp.scp")
        _, b0_hyp = b0(lang)
        lid = read_lid(a.lid_dir, lang)
        if not (set(ref) == set(sys_hyp) == set(b0_hyp) == set(lid)):
            raise ValueError(f"{run}: utterance ids differ between decode, B0 and LID")
        routed_hyp, n = route(lid, tokens[lang], sys_hyp, b0_hyp)
        row = {
            "run": run, "inference": d.name, "fleurs_lang": lang, "system": stem[len(lang) + 1:],
            "n_utts": len(ref), "target_routed": round(n / len(ref), 4),
            "WER_b0": wer(ref, b0_hyp), "WER_oracle": wer(ref, sys_hyp), "WER_routed": wer(ref, routed_hyp),
        }
        for el in FGT_LANGS:
            el_ref, el_b0 = b0_fgt[el]
            fgt = d.parent / f"inference_fgt_{el}/test/hyp.scp"
            el_sys = read_scp(fgt) if fgt.exists() else None
            if el_sys is not None and set(el_sys) != set(el_ref):
                el_sys = None  # incomplete decode (e.g. TIMEOUT)
            row[f"{el}_b0"] = wer(el_ref, el_b0)
            row[f"{el}_unrouted"] = wer(el_ref, el_sys) if el_sys else ""
            try:
                el_hyp, m = route(lid_fgt[el], tokens[lang], el_sys, el_b0)
                row[f"{el}_routed"] = wer(el_ref, el_hyp)
            except KeyError:
                m = sum(p == tokens[lang] for p in lid_fgt[el].values())
                row[f"{el}_routed"] = ""
            row[f"{el}_misrouted"] = m
        rows.append(row)
        print(run, d.name, row["WER_oracle"], row["WER_routed"], flush=True)

    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {a.out}")


if __name__ == "__main__":
    main()
