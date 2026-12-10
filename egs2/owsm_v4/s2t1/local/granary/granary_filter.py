#!/usr/bin/env python3
"""Apply the OWSM CTC-score filter to scored Granary spans, and compare it
with NVIDIA's own ``high_quality`` flag.

The filter is the one in ``yodas3_filter.py``: a quantile over the segment
scores of the pool becomes a threshold, and a unit is kept when every one of
its segment scores is at or above it. On YODAS a unit is a long-form
utterance of many segments, so ``min(...) >= threshold`` removed far more
hours than the quantile named. Here a unit *is* a segment -- Granary chose
the spans and nothing groups them -- so the record-level amplification is 1
by construction and only the duration weighting can move the hours. This
script measures that rather than assuming it.

Two thresholds are reported, and they answer different questions:

  own     the quantile over Granary's own German scores: our filter at the
          production quantile, which is what the agreement table uses
  yodas   exp-012's German production threshold, a fixed number on the same
          scale: how Granary's pseudo-labels compare with YODAS German

Writes one JSON with the retention curve, the 2x2 agreement and its
cluster-bootstrap interval, and the score distributions.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import math
import os
import sys

import numpy as np

QUANTILES = [0.0, 0.025, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
SCORE_QUANTILES = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99]


def read_jsonl_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def load_scores(paths, field):
    """Arrays of score, duration, high_quality and event index, in one order."""
    conf, dur, hq, events, seg_ids = [], [], [], [], []
    event_id = {}
    missing = 0
    for p in paths:
        for r in read_jsonl_gz(p):
            c = r.get(f"conf_{field}")
            if c is None:
                missing += 1
                continue
            conf.append(c)
            dur.append(r["duration"])
            hq.append(bool(r["high_quality"]))
            seg_ids.append(r["seg_id"])
            events.append(event_id.setdefault(r["event"], len(event_id)))
    return (np.asarray(conf, dtype=np.float64), np.asarray(dur, dtype=np.float64),
            np.asarray(hq, dtype=bool), np.asarray(events, dtype=np.int64),
            seg_ids, missing, len(event_id))


def kappa_2x2(keep, hq):
    """Cohen's kappa for two binary labellings of the same items."""
    n = len(keep)
    if n == 0:
        return float("nan")
    a = int(np.sum(keep & hq))
    b = int(np.sum(keep & ~hq))
    c = int(np.sum(~keep & hq))
    d = int(np.sum(~keep & ~hq))
    po = (a + d) / n
    pe = ((a + b) * (a + c) + (c + d) * (b + d)) / (n * n)
    if math.isclose(pe, 1.0):
        return float("nan")
    return (po - pe) / (1 - pe)


def cells(keep, hq, dur):
    a = keep & hq
    b = keep & ~hq
    c = ~keep & hq
    d = ~keep & ~hq
    out = {}
    for name, m in (("keep_hq", a), ("keep_not_hq", b),
                    ("drop_hq", c), ("drop_not_hq", d)):
        out[name] = {"records": int(m.sum()), "hours": float(dur[m].sum() / 3600.0)}
    return out


def cluster_bootstrap_kappa(keep, hq, events, n_events, reps, seed):
    """Kappa under resampling of whole events, which is how the data clusters."""
    rng = np.random.default_rng(seed)
    order = np.argsort(events, kind="stable")
    k_sorted, h_sorted, e_sorted = keep[order], hq[order], events[order]
    starts = np.searchsorted(e_sorted, np.arange(n_events), side="left")
    ends = np.searchsorted(e_sorted, np.arange(n_events), side="right")
    out = []
    for _ in range(reps):
        pick = rng.integers(0, n_events, n_events)
        idx = np.concatenate([np.arange(starts[i], ends[i]) for i in pick])
        out.append(kappa_2x2(k_sorted[idx], h_sorted[idx]))
    return out


def retention(conf, dur, quantiles):
    """What each quantile asks for against what it actually removes."""
    total_h = dur.sum() / 3600.0
    n = len(conf)
    rows = []
    for q in quantiles:
        thr = float(np.quantile(conf, q)) if q > 0 else float(conf.min())
        keep = conf >= thr
        kept_h = float(dur[keep].sum() / 3600.0)
        rows.append({
            "quantile": q,
            "threshold": thr,
            "records_kept": int(keep.sum()),
            "records_kept_pct": 100.0 * keep.sum() / max(1, n),
            "hours_kept": kept_h,
            "hours_kept_pct": 100.0 * kept_h / max(1e-9, total_h),
            "records_removed_pct": 100.0 * (1 - keep.sum() / max(1, n)),
            "hours_removed_pct": 100.0 * (1 - kept_h / max(1e-9, total_h)),
            # >1 means the filter costs more hours than the quantile named
            "amplification_hours": (1 - kept_h / max(1e-9, total_h)) / q if q > 0 else 0.0,
        })
    return rows


def distribution(conf, dur, mask, label):
    sel = conf[mask]
    return {
        "label": label,
        "records": int(mask.sum()),
        "hours": float(dur[mask].sum() / 3600.0),
        "mean": float(sel.mean()) if sel.size else float("nan"),
        "quantiles": {f"q{int(q * 100):02d}": float(np.quantile(sel, q))
                      for q in SCORE_QUANTILES} if sel.size else {},
    }


def text_lid(spans_paths, seg_ids, model_path, field):
    """fastText language id of each scored segment's transcript."""
    import fasttext

    want = set(seg_ids)
    text = {}
    for p in spans_paths:
        for r in read_jsonl_gz(p):
            if r["seg_id"] in want:
                text[r["seg_id"]] = r[field] or r["tn"]
    model = fasttext.load_model(model_path)
    preds = []
    for s in seg_ids:
        t = " ".join((text.get(s) or "").split())
        preds.append(model.predict(t)[0][0].removeprefix("__label__") if t else "<na>")
    return np.asarray(preds)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored", nargs="+", required=True, help="granary_score.py outputs")
    ap.add_argument("--spans", nargs="*", default=[], help="shards, for the LID join")
    ap.add_argument("--out", required=True)
    ap.add_argument("--field", default="tn")
    ap.add_argument("--compare_field", default=None,
                    help="a second scored field, to show what the text form costs")
    ap.add_argument("--quantile", type=float, default=0.10, help="the production quantile")
    ap.add_argument("--yodas_threshold", type=float, default=None,
                    help="exp-012's German production threshold, on the same scale")
    ap.add_argument("--lid_model", default=None)
    ap.add_argument("--lid_label", default="de")
    ap.add_argument("--lid_pool", action="store_true",
                    help="take the quantile over the LID-passing segments, as the "
                         "production rule does, rather than over every segment")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261203)
    a = ap.parse_args(argv)

    paths = sorted(p for p in a.scored if p.endswith(".jsonl.gz"))
    if not paths:
        sys.exit("no scored shards given")
    conf, dur, hq, events, seg_ids, missing, n_events = load_scores(paths, a.field)
    if conf.size == 0:
        sys.exit("no segment carried a score")
    print(f"{conf.size:,} scored segments over {n_events:,} events, "
          f"{dur.sum() / 3600:.1f} h, {missing:,} without a score", flush=True)

    # The production rule takes the quantile over the segments that pass LID,
    # not over every segment, and exp-012 showed the threshold moves with that
    # choice. Both pools are computed so the page can say what the choice cost.
    lid_preds = lid_ok = None
    if a.lid_model:
        lid_preds = text_lid(a.spans, seg_ids, a.lid_model, a.field)
        lid_ok = lid_preds == a.lid_label

    rows = retention(conf, dur, QUANTILES)
    pool_conf = conf[lid_ok] if (a.lid_pool and lid_ok is not None) else conf
    own_thr = float(np.quantile(pool_conf, a.quantile))
    keep = conf >= own_thr

    result = {
        "field": a.field,
        "shards": [os.path.basename(p) for p in paths],
        "pool": {
            "records": int(conf.size),
            "events": n_events,
            "hours": float(dur.sum() / 3600.0),
            "records_without_score": missing,
            "high_quality_records": int(hq.sum()),
            "high_quality_hours": float(dur[hq].sum() / 3600.0),
            "high_quality_records_pct": 100.0 * hq.mean(),
            "high_quality_hours_pct": 100.0 * dur[hq].sum() / max(1e-9, dur.sum()),
        },
        "retention": rows,
        "threshold_own": {
            "quantile": a.quantile,
            "value": own_thr,
            "pool": "lid_passing" if (a.lid_pool and lid_ok is not None) else "all_scored",
            "pool_records": int(pool_conf.size),
            "value_over_all_scored": float(np.quantile(conf, a.quantile)),
            "value_over_lid_passing": float(np.quantile(conf[lid_ok], a.quantile))
            if lid_ok is not None and lid_ok.any() else None,
        },
        "agreement_own": {
            "threshold": own_thr,
            "cells": cells(keep, hq, dur),
            "kappa": kappa_2x2(keep, hq),
            "observed_agreement": float(np.mean(keep == hq)),
        },
        "distributions": [
            distribution(conf, dur, np.ones_like(hq), "all"),
            distribution(conf, dur, hq, "high_quality"),
            distribution(conf, dur, ~hq, "not_high_quality"),
        ],
    }

    if a.bootstrap:
        boot = cluster_bootstrap_kappa(keep, hq, events, n_events, a.bootstrap, a.seed)
        result["agreement_own"]["kappa_ci95"] = [
            float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
        ]
        result["agreement_own"]["bootstrap_reps"] = a.bootstrap

    if a.yodas_threshold is not None:
        k = conf >= a.yodas_threshold
        result["threshold_yodas"] = {
            "value": a.yodas_threshold,
            "records_kept": int(k.sum()),
            "records_kept_pct": 100.0 * k.mean(),
            "hours_kept": float(dur[k].sum() / 3600.0),
            "hours_kept_pct": 100.0 * dur[k].sum() / max(1e-9, dur.sum()),
            "quantile_of_granary_pool": float(np.mean(conf < a.yodas_threshold)),
        }
        result["agreement_yodas"] = {
            "threshold": a.yodas_threshold,
            "cells": cells(k, hq, dur),
            "kappa": kappa_2x2(k, hq),
            "observed_agreement": float(np.mean(k == hq)),
        }

    if a.compare_field:
        c2, d2, _, _, ids2, missing2, _ = load_scores(paths, a.compare_field)
        if c2.size == conf.size:
            delta = c2 - conf
            result["text_form"] = {
                "field": a.compare_field,
                "records": int(c2.size),
                "records_without_score": missing2,
                "mean_delta": float(delta.mean()),
                "median_delta": float(np.median(delta)),
                "fraction_better": float(np.mean(delta > 0)),
                "quantiles": {f"q{int(q * 100):02d}": float(np.quantile(c2, q))
                              for q in SCORE_QUANTILES},
            }
        else:
            result["text_form"] = {"field": a.compare_field,
                                   "error": f"{c2.size} scores against {conf.size}"}

    if lid_ok is not None:
        ok = lid_ok
        result["text_lid"] = {
            "model": os.path.basename(a.lid_model),
            "label": a.lid_label,
            "records_matching": int(ok.sum()),
            "records_matching_pct": 100.0 * ok.mean(),
            "hours_matching": float(dur[ok].sum() / 3600.0),
            "hours_removed_pct": 100.0 * (1 - dur[ok].sum() / max(1e-9, dur.sum())),
            "top_predictions": dict(
                collections.Counter(lid_preds.tolist()).most_common(10)),
            "hours_removed_pct_on_top_of_score_filter": float(
                100.0 * (1 - dur[keep & ok].sum() / max(1e-9, dur[keep].sum()))
            ),
        }

    with open(a.out, "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps({k: v for k, v in result.items()
                      if k not in ("retention", "distributions", "shards")},
                     indent=1), flush=True)
    print("FILTER DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
