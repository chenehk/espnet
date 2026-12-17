#!/usr/bin/env python3
"""Build one corpus' cache and record what it cost.

``run.py --stages create_dataset`` walks every corpus in one process, so a
single failure late in the mixture loses the whole run and nothing says what
any one corpus cost. This drives the same builder lifecycle for one corpus at
a time, which is what makes a corpus a Slurm job.

    python3 build_cache.py --corpus mls --training-config conf/owsm_v4_clean_base.yaml \
        --report /somewhere/mls.json

``--summarise`` re-reads an already built cache and writes the report alone.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from hashlib import blake2b
from pathlib import Path

START_MARKER = "BUILD STARTED"


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def cpu_seconds() -> float:
    """CPU time of this process and of every child that has been reaped."""
    return sum(
        getattr(resource.getrusage(who), field)
        for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)
        for field in ("ru_utime", "ru_stime")
    )


def directory_bytes(root: Path) -> int:
    total = 0
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            try:
                total += os.lstat(os.path.join(dirpath, name)).st_size
            except OSError:
                pass
    return total


def audio_fingerprint(wav_path: str, start: float, end: float) -> int:
    """A small stable key for one span, so hours can be counted once."""
    digest = blake2b(f"{wav_path}\x00{start}\x00{end}".encode(), digest_size=8)
    return int.from_bytes(digest.digest(), "big")


def summarise_split(path: Path) -> dict:
    """Rows, hours and languages of one built split."""
    from datasets import load_from_disk

    dataset = load_from_disk(str(path))
    rows = dataset.num_rows
    row_seconds = 0.0
    audio_seconds = 0.0
    seen: set[int] = set()
    languages: dict[str, int] = {}
    tasks: dict[str, int] = {}
    columns = ["wav_path", "start_time", "end_time", "lang", "task"]
    for batch in dataset.select_columns(columns).to_pandas(batched=True, batch_size=200_000):
        for wav_path, start, end, lang, task in zip(
            batch["wav_path"], batch["start_time"], batch["end_time"],
            batch["lang"], batch["task"],
        ):
            duration = float(end) - float(start)
            row_seconds += duration
            key = audio_fingerprint(wav_path, start, end)
            if key not in seen:
                seen.add(key)
                audio_seconds += duration
            languages[lang] = languages.get(lang, 0) + 1
            tasks[task] = tasks.get(task, 0) + 1
    return {
        "rows": rows,
        "row_hours": row_seconds / 3600.0,
        "audio_hours": audio_seconds / 3600.0,
        "n_languages": len(languages),
        "languages": languages,
        "tasks": sorted(tasks),
    }


def summarise(corpus_root: Path, splits) -> dict:
    """Per-split and total counts for a built corpus, plus its failure rows."""
    report = {"splits": {}, "cache_dir": str(corpus_root)}
    totals = {"rows": 0, "row_hours": 0.0, "audio_hours": 0.0, "failures": 0}
    for split in splits:
        path = corpus_root / split
        if not path.is_dir():
            continue
        log(f"summarising {path}")
        split_report = summarise_split(path)
        failures_path = corpus_root / f"{split}.failures.jsonl"
        split_report["failures"] = (
            sum(1 for _ in failures_path.open(encoding="utf-8"))
            if failures_path.is_file()
            else 0
        )
        split_report["bytes"] = directory_bytes(path)
        report["splits"][split] = split_report
        for key in totals:
            totals[key] += split_report[key]
    report["rows"] = totals["rows"]
    report["row_hours"] = totals["row_hours"]
    report["audio_hours"] = totals["audio_hours"]
    report["failures"] = totals["failures"]
    report["bytes"] = directory_bytes(corpus_root)
    return report


def builder_for(corpus: str, config):
    """Instantiate the builder the mixture names for ``corpus``."""
    from espnet3.components.data.dataset_module import load_dataset_module

    wanted = f".{corpus}"
    for split_name in ("train", "valid", "test"):
        for entry in getattr(config.dataset, split_name, None) or []:
            data_src = str(entry["data_src"])
            if data_src.endswith(wanted):
                module = load_dataset_module(
                    data_src=data_src, recipe_dir=config.get("recipe_dir")
                )
                return module.DatasetBuilder(), data_src
    raise SystemExit(f"{corpus} is not in this config's dataset.train/valid/test")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--training-config", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--summarise", action="store_true",
                        help="only re-read an existing cache and write the report")
    parser.add_argument("--check", action="store_true",
                        help="only resolve the corpus root and exit")
    args = parser.parse_args()

    from espnet3.utils.config_utils import load_and_merge_config
    from omegaconf import OmegaConf

    config = load_and_merge_config(
        Path(args.training_config), config_name="training.yaml"
    )
    builder, data_src = builder_for(args.corpus, config)
    kwargs = OmegaConf.to_container(config.create_dataset, resolve=True)
    corpus_root = Path(
        kwargs["cache"]["cache_dir"]
    ) / builder.CACHE_SUBDIR / "hf_audio_index"
    splits = builder.requested_splits(builder.corpus_options(kwargs.get("corpora")))

    if args.check:
        options = builder.corpus_options(kwargs.get("corpora"))
        root = builder.resolve_source_root(options.get("source_dir"))
        log(f"{args.corpus}: source {root}, splits {splits}, cache {corpus_root}")
        return 0

    report = {
        "corpus": args.corpus,
        "data_src": data_src,
        "training_config": args.training_config,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "host": os.uname().nodename,
        "cpus": os.environ.get("SLURM_CPUS_PER_TASK"),
        "parallel": OmegaConf.to_container(config.parallel, resolve=True)
        if config.get("parallel") else None,
    }

    if not args.summarise:
        if config.get("parallel"):
            from espnet3.parallel.parallel import set_parallel

            set_parallel(config.parallel)

        log(f"{START_MARKER} {args.corpus} -> {corpus_root}")
        report["started"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        wall0, cpu0 = time.time(), cpu_seconds()

        if not builder.is_source_prepared(**kwargs):
            log(f"{args.corpus}: source not prepared, preparing")
            builder.prepare_source(**kwargs)
            report["prepare_source_seconds"] = time.time() - wall0
            report["prepare_source_ran"] = True
        else:
            report["prepare_source_ran"] = False
        prepared = time.time()

        if builder.is_built(**kwargs):
            log(f"{args.corpus}: already built, nothing to do")
            report["build_ran"] = False
        else:
            builder.build(**kwargs)
            report["build_ran"] = True
        report["build_seconds"] = time.time() - prepared
        report["wall_seconds"] = time.time() - wall0
        report["rusage_cpu_seconds"] = cpu_seconds() - cpu0
        report["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        log(
            f"{args.corpus}: built in {report['wall_seconds']:.0f} s "
            f"({report['rusage_cpu_seconds'] / 3600:.1f} rusage CPU-hours)"
        )

    report.update(summarise(corpus_root, splits))
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
    log(
        f"BUILD DONE {args.corpus}: {report['rows']} rows, "
        f"{report['row_hours']:.1f} row-hours, {report['bytes']} bytes"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
