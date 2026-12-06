"""Build uncontaminated Common Voice test sets: CV 27 validated clips minus everything OWSM could have seen in CV 13.

OWSM v3/v4 read CV 13's validated/dev/test tsvs (egs2/owsm_v3/s2t1/local/prepare_commonvoice.py),
so a clip survives only if, against those CV 13 tsvs (--all_cv13: every tsv),
  1. its file name is new,
  2. its sentence text is new (compared after lower-casing and collapsing whitespace),
  3. its speaker (client_id) is new.
Writes data/cv_clean/<locale>/{test.tsv, clips.txt, filter_counts.json}.

  python local/build_cv_clean.py --locales ar mt ga-IE mn da
"""
import argparse
import csv
import json
import sys
from pathlib import Path

csv.field_size_limit(sys.maxsize)
CV13 = Path("/work/hdd/bbjs/shared/corpora/commonvoice/cv-corpus-13.0-2023-03-09")
CV27 = Path("/work/hdd/bbjs/shared/corpora/common_voice_27_0")
# What OWSM's prep read; other/invalidated/reported clips were never trained on.
OWSM_TSVS = ["validated", "dev", "test"]
ALL_TSVS = ["validated", "train", "dev", "test", "other", "invalidated", "reported"]


def read_tsv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def norm(s):
    return " ".join(s.lower().split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--locales", nargs="+", required=True)
    ap.add_argument("--all_cv13", action="store_true",
                    help="also exclude CV 13 other/invalidated/reported, not just what OWSM read")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data" / "cv_clean"))
    a = ap.parse_args()

    for loc in a.locales:
        old_paths, old_sents, old_spk = set(), set(), set()
        for name in ALL_TSVS if a.all_cv13 else OWSM_TSVS:
            p = CV13 / loc / f"{name}.tsv"
            if not p.is_file():
                continue
            for r in read_tsv(p):  # reported.tsv has sentences only
                if r.get("path"):
                    old_paths.add(r["path"])
                if r.get("client_id"):
                    old_spk.add(r["client_id"])
                if r.get("sentence"):
                    old_sents.add(norm(r["sentence"]))

        meta = next((CV27 / loc / "metadata").glob(f"*/{loc}"))
        rows = read_tsv(meta / "validated.tsv")
        dur = {r["clip"]: int(r["duration[ms]"]) for r in read_tsv(meta / "clip_durations.tsv")}

        counts = {"cv27_validated": len(rows)}
        kept = [r for r in rows if r["path"] not in old_paths]
        counts["new_clip"] = len(kept)
        kept = [r for r in kept if norm(r["sentence"]) not in old_sents]
        counts["new_clip+new_sentence"] = len(kept)
        counts["new_clip+new_speaker (sentence may repeat)"] = sum(
            r["path"] not in old_paths and r["client_id"] not in old_spk for r in rows)
        kept = [r for r in kept if r["client_id"] not in old_spk]
        counts["new_clip+new_sentence+new_speaker"] = len(kept)
        counts["speakers"] = len({r["client_id"] for r in kept})
        missing = [r["path"] for r in kept if r["path"] not in dur]
        counts["hours"] = round(sum(dur.get(r["path"], 0) for r in kept) / 3.6e6, 2)
        counts["clips_without_duration"] = len(missing)
        # Sanity check that client_id hashes are stable across releases: CV 27 rows whose
        # clip is in CV 13 should almost all have a CV 13 speaker.
        old_rows = [r for r in rows if r["path"] in old_paths]
        counts["check_old_clips_with_known_speaker"] = (
            round(sum(r["client_id"] in old_spk for r in old_rows) / len(old_rows), 4) if old_rows else None
        )

        out = Path(a.out) / loc
        out.mkdir(parents=True, exist_ok=True)
        cols = ["path", "sentence", "client_id", "gender", "age", "accents"]
        with open(out / "test.tsv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter="\t", quoting=csv.QUOTE_NONE, escapechar="\\")
            w.writerow(cols + ["duration_ms"])
            for r in kept:
                w.writerow([r.get(c, "") for c in cols] + [dur.get(r["path"], "")])
        (out / "clips.txt").write_text("".join(f"{r['path']}\n" for r in kept), encoding="utf-8")
        (out / "filter_counts.json").write_text(json.dumps(counts, indent=1) + "\n", encoding="utf-8")
        print(loc, json.dumps(counts))


if __name__ == "__main__":
    main()
