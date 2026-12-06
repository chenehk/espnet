"""Turn a clean Common Voice test set (local/build_cv_clean.py) into FLEURS layout.

Reads data/cv_clean/<locale>/test.tsv and the clips' mp3s (already extracted to
--mp3_dir), converts each to 16 kHz mono wav, and writes
<out>/data/cv_<fleurs_lang>/{test.tsv, audio/test/*.wav}, which the recipe's
FLEURS loader reads with `dataset_dir: <out>` and `fleurs_lang: cv_<fleurs_lang>`.
The `cv_` prefix keeps the lookup from silently falling back to real FLEURS.

  python local/cv_clean_to_fleurs.py --locale ga-IE --fleurs_lang ga_ie --mp3_dir <dir>
"""
import argparse
import csv
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf

csv.field_size_limit(sys.maxsize)
PROJ = Path(__file__).resolve().parent.parent


def convert(src: Path, dst: Path) -> int:
    if not dst.is_file():
        subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(src),
             "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dst)],
            check=True,
        )
    return sf.info(str(dst)).frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--locale", required=True)
    ap.add_argument("--fleurs_lang", required=True)
    ap.add_argument("--mp3_dir", required=True, type=Path)
    ap.add_argument("--cv_clean", default=PROJ / "data" / "cv_clean", type=Path)
    ap.add_argument("--out", default=PROJ / "data" / "cv_clean_fleurs", type=Path)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()

    with open(a.cv_clean / a.locale / "test.tsv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE, escapechar="\\"))
    lang_dir = a.out / "data" / f"cv_{a.fleurs_lang}"
    wav_dir = lang_dir / "audio" / "test"
    wav_dir.mkdir(parents=True, exist_ok=True)

    missing = [r["path"] for r in rows if not (a.mp3_dir / r["path"]).is_file()]
    if missing:
        sys.exit(f"{len(missing)} mp3s missing from {a.mp3_dir}, e.g. {missing[:3]}")

    wavs = [wav_dir / (Path(r["path"]).stem + ".wav") for r in rows]
    with ThreadPoolExecutor(a.jobs) as pool:
        frames = list(pool.map(convert, [a.mp3_dir / r["path"] for r in rows], wavs))

    # FLEURS columns: id filename raw_transcription transcription chars num_samples gender
    with open(lang_dir / "test.tsv", "w", encoding="utf-8", newline="") as f:
        for i, (r, wav, n) in enumerate(zip(rows, wavs, frames)):
            text = " ".join(r["sentence"].split())
            f.write("\t".join([str(i), wav.name, text, text, "", str(n), r.get("gender", "")]) + "\n")
    hours = sum(frames) / 16000 / 3600
    print(f"{a.locale} -> {lang_dir}: {len(rows)} utterances, {hours:.2f} h")


if __name__ == "__main__":
    main()
