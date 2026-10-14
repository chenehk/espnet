"""Shard lists for cleaning YODAS v3.

    list     write every shard of the languages OWSM has a token for to
             <work_dir>/manifest.tsv (lang, shard, bytes), listing the
             languages left out and why
    todo     print the shards (or, for filter, languages) a stage still has
             to do, one per line, for yodas3.sh to submit
    status   print per-language progress of every stage
"""

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

from utils import TO_ISO_LANGUAGE_CODE
from yodas3_langs import owsm_tokens

REPO = "espnet/yodas3"


def read_manifest(work_dir: Path):
    with open(work_dir / "manifest.tsv") as f:
        return [line.split("\t")[:2] for line in f.read().splitlines()]


def stage_done(work_dir: Path, stage: str, lang: str, shard: str = None) -> bool:
    if stage == "pass1":
        return (work_dir / "pass1" / lang / shard / "DONE").exists()
    if stage == "filter":
        return (work_dir / "filtered" / lang / "summary.json").exists()
    if stage == "pass2":
        return (work_dir / "audio" / lang / shard / "DONE").exists()
    raise ValueError(stage)


def cmd_list(args):
    from ctc_seg import owsm_langs
    from huggingface_hub import HfApi

    api = HfApi()
    langs = sorted(
        e.path.split("/")[-1]
        for e in api.list_repo_tree(REPO, path_in_repo="data", repo_type="dataset")
    )
    if args.langs:
        langs = [lang for lang in langs if lang in args.langs.split(",")]
    rows, skipped = [], {}
    for lang in langs:
        iso = TO_ISO_LANGUAGE_CODE.get(lang)
        if iso is None or not owsm_tokens(iso) <= set(owsm_langs):
            skipped[lang] = iso
            continue
        tree = api.list_repo_tree(
            REPO, path_in_repo=f"data/{lang}/audio", repo_type="dataset"
        )
        for e in tree:
            if e.path.endswith(".tar"):
                rows.append((lang, Path(e.path).stem, e.size))
    args.work_dir.mkdir(parents=True, exist_ok=True)
    with open(args.work_dir / "manifest.tsv", "w") as f:
        for lang, shard, size in sorted(rows):
            f.write(f"{lang}\t{shard}\t{size}\n")
    print(f"{len(rows)} shards of {len({r[0] for r in rows})} languages")
    print(f"left out, with no OWSM language token: {skipped}")


def cmd_todo(args):
    rows = read_manifest(args.work_dir)
    if args.stage == "filter":
        shards = defaultdict(list)
        for lang, shard in rows:
            shards[lang].append(shard)
        for lang, ss in sorted(shards.items()):
            if not stage_done(args.work_dir, "filter", lang) and all(
                stage_done(args.work_dir, "pass1", lang, s) for s in ss
            ):
                print(lang)
        return
    for lang, shard in rows:
        if stage_done(args.work_dir, args.stage, lang, shard):
            continue
        if args.stage == "pass2" and not stage_done(args.work_dir, "filter", lang):
            continue
        print(f"{lang}\t{shard}")


def cmd_status(args):
    rows = read_manifest(args.work_dir)
    total, p1, p2 = Counter(), Counter(), Counter()
    for lang, shard in rows:
        total[lang] += 1
        p1[lang] += stage_done(args.work_dir, "pass1", lang, shard)
        p2[lang] += stage_done(args.work_dir, "pass2", lang, shard)
    print(f"{'lang':5} {'shards':>6} {'pass1':>6} {'filter':>6} {'pass2':>6}")
    for lang in sorted(total):
        filt = "yes" if stage_done(args.work_dir, "filter", lang) else "-"
        print(f"{lang:5} {total[lang]:6d} {p1[lang]:6d} {filt:>6} {p2[lang]:6d}")
    n = sum(total.values())
    print(f"{'all':5} {n:6d} {sum(p1.values()):6d} {'':>6} {sum(p2.values()):6d}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("list", "todo", "status"):
        p = sub.add_parser(name)
        p.add_argument("--work_dir", type=Path, required=True)
        if name == "list":
            p.add_argument("--langs", help="Comma-separated subset, e.g. en,yue")
        if name == "todo":
            p.add_argument(
                "--stage", choices=("pass1", "filter", "pass2"), required=True
            )
    args = parser.parse_args()
    {"list": cmd_list, "todo": cmd_todo, "status": cmd_status}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
