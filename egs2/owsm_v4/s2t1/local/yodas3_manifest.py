"""Shard lists for cleaning YODAS v3 (or YODAS2).

    list     write every shard of the languages OWSM has a token for to
             <work_dir>/manifest.tsv (lang, shard, bytes), listing the
             languages left out and why. For YODAS2 (--source yodas2), the
             shards of a language's subsets <lang>000, <lang>001, ... (manual
             subtitles) and/or <lang>100, ... (automatic captions) are listed
             together as <NNN>_<shard>
    todo     print the shards (or, for filter, languages) a stage still has
             to do, one per line, for yodas3.sh to submit
    status   print per-language progress of every stage
"""

import argparse
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from utils import TO_ISO_LANGUAGE_CODE
from yodas3_langs import owsm_tokens

REPO = {"yodas3": "espnet/yodas3", "yodas2": "espnet/yodas2"}
YODAS2_SUBSET = re.compile(r"^(?P<lang>[a-z]+)(?P<num>\d{3})$")
YODAS2_KIND = {"manual": "0", "auto": "1"}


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


def list_shards(api, args):
    """(lang, shard, bytes) of every shard on the Hub, before language checks."""
    repo = REPO[args.source]
    top = [
        e.path.split("/")[-1]
        for e in api.list_repo_tree(repo, path_in_repo="data", repo_type="dataset")
    ]
    if args.source == "yodas3":
        dirs = [(name, name, "") for name in top]
    else:
        kinds = {YODAS2_KIND[k] for k in args.subsets.split(",")}
        dirs = []
        for name in top:
            m = YODAS2_SUBSET.match(name)
            if m and m["num"][0] in kinds:
                dirs.append((name, m["lang"], m["num"] + "_"))
    if args.langs:
        dirs = [d for d in dirs if d[1] in args.langs.split(",")]
    rows = []
    for subdir, lang, prefix in dirs:
        tree = api.list_repo_tree(
            repo, path_in_repo=f"data/{subdir}/audio", repo_type="dataset"
        )
        for e in tree:
            if e.path.endswith((".tar", ".tar.gz")):
                stem = e.path.split("/")[-1].split(".")[0]
                rows.append((lang, prefix + stem, e.size))
    return rows


def cmd_list(args):
    from ctc_seg import owsm_langs
    from huggingface_hub import HfApi

    rows, skipped = [], {}
    for lang, shard, size in list_shards(HfApi(), args):
        iso = TO_ISO_LANGUAGE_CODE.get(lang)
        if iso is None or not owsm_tokens(iso) <= set(owsm_langs):
            skipped[lang] = iso
            continue
        rows.append((lang, shard, size))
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
            p.add_argument("--source", choices=sorted(REPO), default="yodas3")
            p.add_argument(
                "--subsets",
                default="manual",
                help="YODAS2 only: manual, auto, or manual,auto",
            )
        if name == "todo":
            p.add_argument(
                "--stage", choices=("pass1", "filter", "pass2"), required=True
            )
    args = parser.parse_args()
    {"list": cmd_list, "todo": cmd_todo, "status": cmd_status}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
