"""Pack the kept utterances of one cleaned work dir and upload them to a
private Hugging Face dataset repo.

Each language's per-shard <rule_dir>/<lang>/<shard>.jsonl.gz files are
concatenated (gzip members) into data/<lang>/<lang>-NNNNN.jsonl.gz of about
--chunk_gb each; summaries go to summary/<lang>.json and summary.tsv, and a
README describes the cleaning. The staging folder is <work_dir>/hf_upload/.

    python local/yodas3_upload.py --work_dir /work/hdd/bbjs/sjin2/yodas3 \
        --rule_dir filtered_final --repo espnet/yodas3-clean-metadata \
        --source yodas3
"""

import argparse
import json
import shutil
from pathlib import Path

from huggingface_hub import HfApi

SOURCE_REPO = {"yodas3": "espnet/yodas3", "yodas2": "espnet/yodas2"}

README = """---
license: cc-by-3.0
pretty_name: {name}
tags:
- speech
- asr
- yodas
---

# {name}

Cleaned utterance metadata for [{src}](https://huggingface.co/datasets/{src}):
which 30 s long-form utterances survive the cleaning, with their text, timing and
CTC alignment scores. **No audio is included**; each row points into the source
dataset's audio.

## Cleaning

The OWSM v4 YODAS cleaning (arXiv:2506.00338, Sec. 2.1), run with
`egs2/owsm_v4/s2t1/local/yodas3*.py` (ESPnet branch `egs3/yodas-clean`):

1. CTC segmentation of each recording's subtitles with OWSM-CTC v4 1B
   (`espnet/owsm_ctc_v4_1B`), grouped into long-form utterances of up to 30 s.
2. LID: the subtitle text and the previous text must be predicted as the labelled
   language (fastText lid.176, GlotLID where lid.176 lacks the language), and the
   label must be among the top 3 predictions of the speech LID Frontia-177
   (`espnet/frontia-lid-177-specaug-v1.0`) for the utterance audio.
3. CTC score: an utterance is kept if every segment's confidence is at or above
   the language's threshold, the 10% segment quantile over the utterances whose
   label is Frontia's top-1 prediction.

Totals: {n_lang} languages, {kept_h:,.0f} h kept of {lf_h:,.0f} h long-form
({utts:,} utterances).

## Files

- `data/<lang>/<lang>-NNNNN.jsonl.gz`: one JSON object per kept utterance:
  `utt_id`, `wav_id` (recording id in {src}), `wav_path`
  (`{source}://<lang>/<shard>/<wav_id>`, the shard holding the audio),
  `start_time` / `end_time` (seconds in the recording), `lang`, `task`, `text`,
  `asr_text`, `prev_text`, `text_with_time`, `confidences` (one CTC confidence
  per subtitle segment).
  Files are packed by size, about 1 GB each, from whole per-shard files: one
  file can hold several audio shards (a shard is never split), so take the
  shard from `wav_path`, never from the file name.
- `summary/<lang>.json`: thresholds, speech-LID recall and hours / utterances
  per stage for the language.
- `summary.tsv`: the same, one row per language.

{shard_note}

## License

Derived from {src}, released under CC BY 3.0; this metadata keeps that license.
"""

SHARD_NOTE = {
    "yodas3": "Shard names are YODAS v3's: `<lang>/<shard>` is "
    "`data/<lang>/audio/<shard>.tar` in espnet/yodas3.",
    "yodas2": "Shard names are `<NNN>_<shard>`: `<lang>/<NNN>_<shard>` is "
    "`data/<lang><NNN>/audio/<shard>.tar.gz` in espnet/yodas2 (`0NN` manual "
    "subtitles, `1NN` automatic captions).",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work_dir", type=Path, required=True)
    ap.add_argument("--rule_dir", default="filtered_final")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--source", choices=sorted(SOURCE_REPO), required=True)
    ap.add_argument("--chunk_gb", type=float, default=1.0)
    ap.add_argument("--no_upload", action="store_true")
    args = ap.parse_args()

    src_dir = args.work_dir / args.rule_dir
    # a language packed by an earlier, interrupted run is kept (marked .packed),
    # as is the upload's own resume state under the staging folder
    stage = args.work_dir / "hf_upload" / args.repo.split("/")[-1]
    (stage / "summary").mkdir(parents=True, exist_ok=True)
    limit = args.chunk_gb * 1e9
    rows, totals = [], dict(lf=0.0, kept=0.0, utts=0)
    for summary_path in sorted(src_dir.glob("*/summary.json")):
        lang = summary_path.parent.name
        s = json.loads(summary_path.read_text())
        shutil.copy(summary_path, stage / "summary" / f"{lang}.json")
        rows.append(s)
        totals["lf"] += s["hours"]["longform"]
        totals["kept"] += s["hours"]["score"]
        totals["utts"] += s["utterances"]["score"]
        out_dir = stage / "data" / lang
        parts = sorted(summary_path.parent.glob("*.jsonl.gz"))
        if out_dir.exists() and not (out_dir / ".packed").exists():
            # packing only concatenates, so a complete language has the same bytes
            packed = sum(f.stat().st_size for f in out_dir.glob("*.jsonl.gz"))
            if packed == sum(f.stat().st_size for f in parts):
                (out_dir / ".packed").touch()
        if (out_dir / ".packed").exists():
            continue
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True)
        idx, size, out = 0, 0, None
        for part in parts:
            if out is None or size >= limit:
                if out:
                    out.close()
                out = open(out_dir / f"{lang}-{idx:05d}.jsonl.gz", "wb")
                idx, size = idx + 1, 0
            with open(part, "rb") as f:
                shutil.copyfileobj(f, out)
            size += part.stat().st_size
        if out:
            out.close()
        (out_dir / ".packed").touch()
    cols = ["lang", "shards", "speech_recall", "threshold"]
    with open(stage / "summary.tsv", "w") as f:
        f.write("\t".join(cols + ["longform_h", "lid_h", "kept_h", "kept_utts"]) + "\n")
        for s in rows:
            f.write(
                "\t".join(str(s[c]) for c in cols)
                + f"\t{s['hours']['longform']:.2f}\t{s['hours']['lid']:.2f}"
                f"\t{s['hours']['score']:.2f}\t{s['utterances']['score']}\n"
            )
    name = args.repo.split("/")[-1]
    (stage / "README.md").write_text(
        README.format(
            name=name, src=SOURCE_REPO[args.source], source=args.source,
            n_lang=len(rows), kept_h=totals["kept"], lf_h=totals["lf"],
            utts=totals["utts"], shard_note=SHARD_NOTE[args.source],
        )
    )
    print(f"staged {len(rows)} languages, {totals['kept']:,.0f} h, in {stage}", flush=True)
    if args.no_upload:
        return
    api = HfApi()
    api.create_repo(args.repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_large_folder(repo_id=args.repo, folder_path=str(stage), repo_type="dataset", private=True,
        ignore_patterns=["**/.packed", ".packed"],
    )
    print(f"uploaded to https://huggingface.co/datasets/{args.repo}", flush=True)


if __name__ == "__main__":
    main()
