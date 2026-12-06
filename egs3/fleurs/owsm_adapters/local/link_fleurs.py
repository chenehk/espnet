"""Expose the extracted FLEURS-102 archives (32-bit float wav) as <out>/data/<lang>/ symlinks and validate them.

The shared HF cache stores each language in downloads/extracted/<sha256>/<lang>/ with
{train,dev,test}.tsv and audio/{train,dev,test}/*.wav, which is the google/fleurs
layout recipe/dataset/builder.py reads.
"""

import argparse
import csv
import json
import os
from pathlib import Path

import soundfile as sf

SPLITS = ("train", "dev", "test")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--extracted", default="/work/hdd/bbjs/shared/corpora/fleurs/downloads/extracted")
    p.add_argument("--out", default="/work/hdd/bjdh/sjin2/proj/data/fleurs")
    args = p.parse_args()

    data = Path(args.out) / "data"
    data.mkdir(parents=True, exist_ok=True)
    report = {}
    for h in sorted(os.listdir(args.extracted)):
        root = Path(args.extracted) / h
        if not root.is_dir():
            continue
        for lang in os.listdir(root):
            src = root / lang
            link = data / lang
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(src)
            info = {}
            for split in SPLITS:
                with open(src / f"{split}.tsv", newline="") as f:
                    files = [r[1] for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)]
                wavs = set(os.listdir(src / "audio" / split))
                missing = [x for x in files if x not in wavs]
                first = src / "audio" / split / files[0]
                meta = sf.info(str(first))
                sr, ch, sw = meta.samplerate, meta.channels, meta.subtype
                info[split] = {"rows": len(files), "wavs": len(wavs), "missing": len(missing),
                               "sr": sr, "channels": ch, "sampwidth": sw}
            report[lang] = info
    (Path(args.out) / "fleurs_index.json").write_text(json.dumps(report, indent=1, sort_keys=True))

    bad = {l: i for l, i in report.items()
           if any(s["missing"] or s["sr"] != 16000 or s["channels"] != 1 for s in i.values())}
    tot = {s: sum(i[s]["rows"] for i in report.values()) for s in SPLITS}
    print(f"languages: {len(report)}  rows per split: {tot}")
    print(f"languages with missing wavs or non-16k/mono audio: {len(bad)}")
    for l, i in sorted(bad.items()):
        print(" ", l, {s: (v["missing"], v["sr"], v["channels"]) for s, v in i.items()})


if __name__ == "__main__":
    main()
