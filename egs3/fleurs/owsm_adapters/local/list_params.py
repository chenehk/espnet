"""Print OWSM parameter names and counts, to write `trainable` regexes for partial FT.

  python ../local/list_params.py                 # grouped summary
  python ../local/list_params.py --full          # every tensor
  python ../local/list_params.py --test 'encoder\\.encoders\\.[45]\\.'   # what a regex selects
  python ../local/list_params.py --modules --test 'feed_forward$'   # module names, for adapter targets
"""
import argparse
import re
from collections import OrderedDict

from espnet2.bin.s2t_inference import Speech2Text

ap = argparse.ArgumentParser()
ap.add_argument("--model_tag", default="espnet/owsm_v4_base_102M")
ap.add_argument("--full", action="store_true")
ap.add_argument("--test", nargs="*", default=[])
ap.add_argument("--modules", action="store_true", help="match/list module names instead of parameters")
a = ap.parse_args()

model = Speech2Text.from_pretrained(model_tag=a.model_tag, device="cpu").s2t_model
if a.modules:
    mods = [(n, m) for n, m in model.named_modules() if n]
    pats = [re.compile(t) for t in a.test]
    for n, m in mods:
        if not pats or any(r.search(n) for r in pats):
            print(f"{type(m).__name__:>28}  {n}")
    raise SystemExit
params = list(model.named_parameters())
total = sum(p.numel() for _, p in params)
if a.test:
    pats = [re.compile(t) for t in a.test]
    sel = [(n, p) for n, p in params if any(r.search(n) for r in pats)]
    for n, p in sel:
        print(f"{p.numel():>10,}  {n}")
    print(f"selected {sum(p.numel() for _, p in sel):,} / {total:,} params in {len(sel)} tensors")
elif a.full:
    for n, p in params:
        print(f"{p.numel():>10,}  {n}")
else:
    groups = OrderedDict()
    for n, p in params:
        parts = n.split(".")
        key = ".".join(parts[:3] if parts[1] in ("encoders", "decoders") else parts[:2])
        groups[key] = groups.get(key, 0) + p.numel()
    for k, v in groups.items():
        print(f"{v:>12,}  {k}")
    print(f"{total:>12,}  TOTAL")
