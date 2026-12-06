"""Write a training config whose train/dev sets mix several FLEURS languages (A3 shared adapter).

  python ../local/make_shared_config.py --base <training.yaml> --out <out.yaml> \
      --exp_tag <tag> --langs ar_eg mt_mt ...

Each language keeps its own OWSM language token in the decoder prompt. `fleurs_lang`
stays the first language only so the single-language `create_dataset` check has a value.
"""
import argparse
import csv

from omegaconf import OmegaConf

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--exp_tag", required=True)
ap.add_argument("--langs", nargs="+", required=True)
ap.add_argument("--lang_map", default="../data/fleurs/lang_map.tsv")
a = ap.parse_args()

with open(a.lang_map, encoding="utf-8") as f:
    rows = list(csv.reader(f, delimiter="\t"))[1:]
tok = {r[0]: r[1] for r in rows}
missing = [l for l in a.langs if l not in tok]
if missing:
    raise SystemExit(f"not in {a.lang_map}: {missing}")

cfg = OmegaConf.load(a.base)
cfg.exp_tag = a.exp_tag
cfg.fleurs_lang = a.langs[0]
cfg.owsm_lang = tok[a.langs[0]]


def entries(split, prefix):
    return [{"name": f"{prefix}_{l}",
             "data_src_args": {"split": split, "lang": l, "lang_sym": f"<{tok[l]}>",
                               "task_sym": "${task_sym}", "corpus_dir": "${dataset_dir}"}}
            for l in a.langs]


cfg.dataset.train = entries("train", "train")
cfg.dataset.valid = entries("dev", "dev")
OmegaConf.save(cfg, a.out)
print(f"wrote {a.out}: {len(a.langs)} languages, exp_tag {a.exp_tag}")
