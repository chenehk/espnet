"""Phase 5 analysis over every finished run: merged results, error types, F1 learning curves, figures.

  python ../local/phase5_analysis.py --out exp/phase5 --figs ../report/11751_Project_Wavlab/figs   (from recipe/)
Writes runs.tsv (one row per language x method, FLEURS and clean CV), errors_by_method.tsv,
f1_curves.tsv, examples.txt, and fig_params.pdf / fig_cv.pdf / fig_f1_curves.pdf.
"""
import argparse
import json
import re
from datetime import datetime
from pathlib import Path

import jiwer

LANGS = ["ar_eg", "mt_mt", "ga_ie", "mn_mn", "da_dk"]
CV_LANGS = ["ga_ie", "da_dk", "mn_mn"]  # ar_eg has 140 clean clips, mt_mt 3
LANG_NAME = {"ar_eg": "Arabic", "mt_mt": "Maltese", "ga_ie": "Irish", "mn_mn": "Mongolian", "da_dk": "Danish"}
SHARED = "sharedar-mt-ga-mn-da"
TOTAL_PARAMS = 101_920_292

# (family, method id, label)
METHODS = [
    ("B0", "pretrained", "Pretrained"),
    ("F1", "fullft", "Full fine-tuning"),
    ("F2", "partial_enc2", "Encoder top-2 blocks"),
    ("F2", "partial_enc3", "Encoder top-3 blocks"),
    ("F2", "partial_dec", "Decoder (all)"),
    ("F2", "partial_dec2", "Decoder top-2 blocks"),
    ("F2", "partial_xattn", "Decoder cross-attention"),
    ("F2", "partial_head", "Output layer + CTC head"),
    ("A1", "adapter_houlsby_enc_b64", "Houlsby enc b64"),
    ("A1", "adapter_houlsby_dec_b64", "Houlsby dec b64"),
    ("A1", "adapter_houlsby_ffn_b32", "Houlsby enc+dec b32"),
    ("A1", "adapter_houlsby_ffn_b64", "Houlsby enc+dec b64"),
    ("A1", "adapter_houlsby_ffn_b128", "Houlsby enc+dec b128"),
    ("A2", "adapter_lora_qv_r4", "LoRA q,v r4"),
    ("A2", "adapter_lora_qv_r8", "LoRA q,v r8"),
    ("A2", "adapter_lora_qv_r16", "LoRA q,v r16"),
    ("A2", "adapter_lora_all_r8", "LoRA all r8"),
    ("A3", "shared_houlsby_ffn_b64", "Shared Houlsby enc+dec b64"),
    ("A3", "shared_lora_qv_r8", "Shared LoRA q,v r8"),
]


def locate(exp, hk, lang, method):
    """(run dir for FLEURS decode + train.log, FLEURS inference dir, clean-CV inference dir)."""
    if method == "pretrained":
        run = exp / f"owsm_v4_base_fleurs_{lang}"
        return run, run / "inference_pretrained", run / "inference_pretrained_cvclean"
    if method.startswith("shared_"):
        run = exp / f"owsm_v4_base_fleurs_{SHARED}_adapter_{method[len('shared_'):]}"
        return run, run / f"inference_adapter_{lang}", run / f"inference_adapter_{lang}_cvclean"
    name = f"owsm_v4_base_fleurs_{lang}_{method}"
    if method.startswith("partial_"):
        return hk / name, hk / name / "inference_ft", exp / name / "inference_ft_cvclean"
    inf = "inference_ft" if method == "fullft" else "inference_adapter"
    return exp / name, exp / name / inf, exp / name / f"{inf}_cvclean"


def read_scp(p):
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        k, _, v = line.partition(" ")
        out[k] = v.strip()
    return out


def error_types(inf):
    """Corpus S/D/I as % of reference words, and % of utterances whose hyp is >2x the ref length."""
    t = inf / "test"
    if not (t / "hyp_norm.scp").is_file():
        return None
    ref, hyp = read_scp(t / "ref_norm.scp"), read_scp(t / "hyp_norm.scp")
    keys = [k for k in ref if ref[k]]
    o = jiwer.process_words([ref[k] for k in keys], [hyp.get(k, "") for k in keys])
    n = sum(len(ref[k].split()) for k in keys)
    runaway = sum(len(hyp.get(k, "").split()) > 2 * len(ref[k].split()) for k in keys)
    official = wer_of(inf / "metrics.json")
    return {
        "wer": official if official is not None else 100 * (o.substitutions + o.deletions + o.insertions) / n,
        "sub": 100 * o.substitutions / n,
        "del": 100 * o.deletions / n,
        "ins": 100 * o.insertions / n,
        "runaway": 100 * runaway / len(keys),
        "n_utt": len(keys),
    }


TS = re.compile(r"\] (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) ")
EPOCH = re.compile(r"epoch_summary:(\d+)epoch:(train|valid):.*?\bacc=([\d.]+).*?\bloss=([\d.]+)")
PARAMS = re.compile(r"partial FT: training ([\d,]+) / ")


def parse_train_log(log):
    """Trainable params, minutes for the last complete 20-epoch run, per-epoch curves."""
    if not log.is_file():
        return None, None, {}
    params, valid_ts, curves = None, [], {}
    for line in log.read_text(errors="replace").splitlines():
        if m := PARAMS.search(line):
            params = int(m.group(1).replace(",", ""))
        if m := EPOCH.search(line):
            ep, split = int(m.group(1)), m.group(2)
            curves[(ep, split)] = (float(m.group(3)), float(m.group(4)))  # last run wins
            if split == "valid":
                ts = datetime.strptime(TS.search(line).group(1), "%Y-%m-%d %H:%M:%S")
                if ep == 1:
                    valid_ts = []
                valid_ts.append(ts)
    minutes = None
    if len(valid_ts) >= 2:  # epoch 1 -> N spans N-1 epochs
        n = len(valid_ts)
        minutes = (valid_ts[-1] - valid_ts[0]).total_seconds() / 60 * n / (n - 1)
    return params, minutes, curves


def fmt(v, nd=2):
    return "" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="exp", type=Path)
    ap.add_argument("--hkim41_exp", default="../recipe_hkim41/exp", type=Path)
    ap.add_argument("--out", default="exp/phase5", type=Path)
    ap.add_argument("--figs", type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    rows, curves = [], {}
    for lang in LANGS:
        for fam, mid, label in METHODS:
            run, fl, cv = locate(a.exp, a.hkim41_exp, lang, mid)
            params, minutes, cur = parse_train_log(run / "train.log")
            if mid == "pretrained":
                params = 0
            elif mid == "fullft":
                params = TOTAL_PARAMS
                curves[lang] = cur
            r = {"lang": lang, "family": fam, "method": mid, "label": label,
                 "params": params, "train_min": minutes,
                 "fleurs": error_types(fl), "cv": error_types(cv) if lang in CV_LANGS else None}
            rows.append(r)
            print(lang, mid, "fleurs" if r["fleurs"] else "NO-FLEURS", "cv" if r["cv"] else "-", flush=True)

    cols = ["wer", "sub", "del", "ins", "runaway", "n_utt"]
    with open(a.out / "runs.tsv", "w") as f:
        f.write("\t".join(["lang", "family", "method", "label", "params", "train_min"]
                          + [f"fleurs_{c}" for c in cols] + [f"cv_{c}" for c in cols]) + "\n")
        for r in rows:
            vals = [r["lang"], r["family"], r["method"], r["label"], fmt(r["params"]), fmt(r["train_min"], 1)]
            for s in ("fleurs", "cv"):
                vals += [fmt(r[s][c]) if r[s] else "" for c in cols]
            f.write("\t".join(vals) + "\n")

    # Mean over the 5 target languages (FLEURS) and the 3 clean-CV languages.
    agg = []
    for fam, mid, label in METHODS:
        rr = [r for r in rows if r["method"] == mid]
        e = {}
        for s, langs in (("fleurs", LANGS), ("cv", CV_LANGS)):
            got = [r[s] for r in rr if r["lang"] in langs and r[s]]
            e[s] = ({c: sum(g[c] for g in got) / len(got) for c in cols[:5]} if len(got) == len(langs) else None)
        ps = [r["params"] for r in rr if r["params"] is not None]
        ms = [r["train_min"] for r in rr if r["train_min"] is not None]
        agg.append({"family": fam, "method": mid, "label": label,
                    "params": max(ps) if ps else None,
                    "train_min": (ms[0] if mid.startswith("shared_") else sum(ms) / len(ms)) if ms else None,
                    **e})
    with open(a.out / "errors_by_method.tsv", "w") as f:
        f.write("family\tmethod\tlabel\tparams\ttrain_min\t"
                + "\t".join(f"{s}_{c}" for s in ("fleurs", "cv") for c in cols[:5]) + "\n")
        for g in agg:
            vals = [g["family"], g["method"], g["label"], fmt(g["params"]), fmt(g["train_min"], 1)]
            for s in ("fleurs", "cv"):
                vals += [fmt(g[s][c]) if g[s] else "" for c in cols[:5]]
            f.write("\t".join(vals) + "\n")

    with open(a.out / "f1_curves.tsv", "w") as f:
        f.write("lang\tepoch\ttrain_acc\ttrain_loss\tvalid_acc\tvalid_loss\n")
        for lang, cur in curves.items():
            for ep in range(1, 21):
                if (ep, "train") in cur and (ep, "valid") in cur:
                    f.write(f"{lang}\t{ep}\t{cur[ep, 'train'][0]}\t{cur[ep, 'train'][1]}\t"
                            f"{cur[ep, 'valid'][0]}\t{cur[ep, 'valid'][1]}\n")

    write_examples(a, rows)
    write_tex_tables(a.out, rows, agg)
    write_forgetting(a)
    if a.figs:
        plots(a.figs, rows, agg, curves)


TEX_LABEL = {
    "pretrained": "Pretrained OWSM v4 base", "fullft": "Full fine-tuning",
    "partial_enc2": "Encoder top-2 blocks", "partial_enc3": "Encoder top-3 blocks",
    "partial_dec": "Decoder (all, incl.\\ embedding)", "partial_dec2": "Decoder top-2 blocks",
    "partial_xattn": "Decoder cross-attention", "partial_head": "Output layer + CTC head",
    "adapter_houlsby_enc_b64": "Houlsby, encoder, $b$=64", "adapter_houlsby_dec_b64": "Houlsby, decoder, $b$=64",
    "adapter_houlsby_ffn_b32": "Houlsby, enc+dec, $b$=32", "adapter_houlsby_ffn_b64": "Houlsby, enc+dec, $b$=64",
    "adapter_houlsby_ffn_b128": "Houlsby, enc+dec, $b$=128",
    "adapter_lora_qv_r4": "LoRA q,v, $r$=4", "adapter_lora_qv_r8": "LoRA q,v, $r$=8",
    "adapter_lora_qv_r16": "LoRA q,v, $r$=16", "adapter_lora_all_r8": "LoRA all linear, $r$=8",
    "shared_houlsby_ffn_b64": "Shared Houlsby, enc+dec, $b$=64", "shared_lora_qv_r8": "Shared LoRA q,v, $r$=8",
}


def tex_params(p):
    if p == 0:
        return "0"
    return f"{p / 1e6:.1f}M" if p >= 1e6 else f"{p / 1e6:.2f}M"


def write_tex_tables(out, rows, agg):
    """results_rows.tex: body of the main results table; errors_rows.tex: body of the error-type table."""
    cell = {(r["lang"], r["method"]): r for r in rows}
    lines, prev = [], None
    best = {}
    for s, langs in (("fleurs", LANGS), ("cv", CV_LANGS)):
        for l in langs:
            vals = [cell[l, m][s]["wer"] for _, m, _ in METHODS[1:] if cell[l, m][s]]
            best[s, l] = min(vals)
    for fam, mid, _ in METHODS:
        if prev is not None and fam != prev:
            lines.append("\\midrule")
        g = next(x for x in agg if x["method"] == mid)
        out_cells = []
        for s, langs in (("fleurs", LANGS), ("cv", CV_LANGS)):
            for l in langs:
                e = cell[l, mid][s]
                v = "--" if e is None else f"{e['wer']:.1f}"
                if e is not None and mid != "pretrained" and abs(e["wer"] - best[s, l]) < 1e-9:
                    v = f"\\textbf{{{v}}}"
                out_cells.append(v)
            out_cells.append("--" if g[s] is None else f"{g[s]['wer']:.1f}")
        tag = fam if fam != prev else ""
        lines.append(f"{tag} & {TEX_LABEL[mid]} & {tex_params(g['params'])} & " + " & ".join(out_cells) + " \\\\")
        prev = fam
    (out / "results_rows.tex").write_text("\n".join(lines) + "\n")

    show = ["pretrained", "fullft", "partial_enc3", "partial_head", "adapter_houlsby_enc_b64",
            "adapter_houlsby_dec_b64", "adapter_houlsby_ffn_b128", "adapter_lora_qv_r8",
            "adapter_lora_all_r8", "shared_houlsby_ffn_b64"]
    short = {"pretrained": "B0", "fullft": "F1", "partial_enc3": "F2 enc top-3", "partial_head": "F2 output heads",
             "adapter_houlsby_enc_b64": "A1 enc $b$64", "adapter_houlsby_dec_b64": "A1 dec $b$64",
             "adapter_houlsby_ffn_b128": "A1 enc+dec $b$128", "adapter_lora_qv_r8": "A2 q,v $r$8",
             "adapter_lora_all_r8": "A2 all $r$8", "shared_houlsby_ffn_b64": "A3 Houlsby $b$64"}
    lines = []
    for mid in show:
        g = next(x for x in agg if x["method"] == mid)
        f, c = g["fleurs"], g["cv"]
        lines.append(f"{short[mid]} & {f['sub']:.1f} & {f['del']:.1f} & {f['ins']:.1f} & {f['runaway']:.1f} & "
                     + (f"{c['sub']:.1f} & {c['del']:.1f} & {c['ins']:.1f}" if c else "-- & -- & --") + " \\\\")
    (out / "errors_rows.tex").write_text("\n".join(lines) + "\n")


FGT_LANGS = ["en_us", "es_419", "de_de"]


def wer_of(metrics):
    if not metrics.is_file():
        return None
    return json.loads(metrics.read_text())["espnet3.systems.asr.metrics.wer.WER"]["test"]["WER"]


def write_forgetting(a):
    """WER on en_us/es_419/de_de FLEURS test: B0, and F1/F2 checkpoints (mean, max and count over the 5 targets)."""
    with open(a.out / "forgetting.tsv", "w") as f:
        f.write("method\t" + "\t".join(f"{e}_mean\t{e}_max\t{e}_n" for e in FGT_LANGS) + "\n")
        b0 = [wer_of(a.exp / f"owsm_v4_base_fleurs_{e}/inference_pretrained/metrics.json") for e in FGT_LANGS]
        f.write("pretrained\t" + "\t".join(f"{v}\t{v}\t1" for v in b0) + "\n")
        for mid in ["fullft"] + [m for _, m, _ in METHODS if m.startswith("partial_")]:
            cells = []
            for e in FGT_LANGS:
                vs = []
                for lang in LANGS:
                    run, _, _ = locate(a.exp, a.hkim41_exp, lang, mid)
                    v = wer_of(run / f"inference_fgt_{e}/metrics.json")
                    if v is not None:
                        vs.append(v)
                cells.append(f"{sum(vs) / len(vs):.2f}\t{max(vs):.2f}\t{len(vs)}" if vs else "\t\t0")
            f.write(mid + "\t" + "\t".join(cells) + "\n")


def write_examples(a, rows):
    """Short FLEURS test utterances per language: reference vs B0, F1 and two adapters."""
    show = ["pretrained", "fullft", "adapter_houlsby_ffn_b128", "adapter_lora_all_r8", "adapter_lora_qv_r8"]
    with open(a.out / "examples.txt", "w", encoding="utf-8") as f:
        for lang in LANGS:
            hyps = {}
            for mid in show:
                _, fl, _ = locate(a.exp, a.hkim41_exp, lang, mid)
                if (fl / "test/hyp_norm.scp").is_file():
                    hyps[mid] = read_scp(fl / "test/hyp_norm.scp")
                    ref = read_scp(fl / "test/ref_norm.scp")
            keys = sorted((k for k in ref if 5 <= len(ref[k].split()) <= 9), key=lambda k: len(ref[k]))[:4]
            for k in keys:
                f.write(f"== {lang} {k}\nREF  {ref[k]}\n")
                for mid in show:
                    if mid in hyps:
                        f.write(f"{mid:28s} {hyps[mid].get(k, '')}\n")
                f.write("\n")


# Reference categorical palette, slots 1-4, plus neutral ink for the B0/F1 anchors.
FAM_STYLE = {
    "F2": ("#2a78d6", "s", "Partial FT (F2)"),
    "A1": ("#eb6834", "o", "Houlsby (A1)"),
    "A2": ("#1baf7a", "^", "LoRA (A2)"),
    "A3": ("#eda100", "D", "Shared (A3)"),
}
INK, INK2 = "#0b0b0b", "#52514e"
LANG_STYLE = {"ga_ie": ("#2a78d6", "o"), "da_dk": ("#eb6834", "s"), "mn_mn": ("#1baf7a", "^")}


def plots(figdir, rows, agg, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.grid": True, "grid.color": "#e4e3df",
                         "grid.linewidth": 0.5, "pdf.fonttype": 42, "legend.frameon": False})

    # 1. Mean FLEURS WER vs trainable params.
    fig, ax = plt.subplots(figsize=(3.35, 2.3))
    by = {g["method"]: g for g in agg}
    b0, f1 = by["pretrained"]["fleurs"]["wer"], by["fullft"]
    ax.axhline(b0, color=INK2, lw=1, ls=":")
    ax.text(1.1e5, b0 + 0.8, f"pretrained ({b0:.1f})", color=INK2, va="bottom", fontsize=6)
    ax.scatter([f1["params"]], [f1["fleurs"]["wer"]], s=30, color=INK, marker="*", zorder=3,
               label="Full FT (F1)", edgecolors="white", linewidths=0.6)
    for fam, (c, mk, name) in FAM_STYLE.items():
        pts = [g for g in agg if g["family"] == fam and g["fleurs"]]
        ax.scatter([g["params"] for g in pts], [g["fleurs"]["wer"] for g in pts], s=22, color=c,
                   marker=mk, label=name, zorder=3, edgecolors="white", linewidths=0.6)
    # (method, offset in points, horizontal alignment)
    for mid, (dx, dy), ha in [("adapter_lora_all_r8", (6, -9), "left"),
                              ("adapter_houlsby_enc_b64", (-5, -3), "right"),
                              ("adapter_houlsby_dec_b64", (5, 1), "left"),
                              ("partial_enc3", (5, -3), "left"),
                              ("partial_head", (0, 5), "center"),
                              ("shared_houlsby_ffn_b64", (5, -1), "left"),
                              ("shared_lora_qv_r8", (5, 1), "left")]:
        g = by[mid]
        text = "LoRA all r8, Houlsby enc+dec b128" if mid == "adapter_lora_all_r8" else g["label"]
        ax.annotate(text, (g["params"], g["fleurs"]["wer"]), xytext=(dx, dy),
                    textcoords="offset points", ha=ha, fontsize=5.5, color=INK2)
    ax.annotate("Full FT", (f1["params"], f1["fleurs"]["wer"]), xytext=(0, 5),
                textcoords="offset points", ha="center", fontsize=5.5, color=INK2)
    ax.set_xscale("log")
    ax.set_xlim(8e4, 2e8)
    ax.set_ylim(40, 110)
    ax.set_xlabel("Trainable parameters")
    ax.set_ylabel("FLEURS WER (%), mean of 5 langs")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.86), ncol=3, fontsize=5.5,
              handletextpad=0.3, columnspacing=0.8)
    fig.tight_layout(pad=0.3)
    fig.savefig(figdir / "fig_params.pdf")
    plt.close(fig)

    # 2. FLEURS vs clean-CV WER per run.
    fig, ax = plt.subplots(figsize=(3.35, 2.3))
    ax.plot([40, 105], [40, 105], color=INK2, lw=0.8, ls=":")
    for lang, (c, mk) in LANG_STYLE.items():
        pts = [r for r in rows if r["lang"] == lang and r["fleurs"] and r["cv"]]
        ax.scatter([r["fleurs"]["wer"] for r in pts], [r["cv"]["wer"] for r in pts], s=16, color=c,
                   marker=mk, label=LANG_NAME[lang], zorder=3, edgecolors="white", linewidths=0.5)
        for r in pts:
            if r["method"] in ("pretrained", "fullft"):
                ax.annotate("B0" if r["method"] == "pretrained" else "F1",
                            (r["fleurs"]["wer"], r["cv"]["wer"]), xytext=(3, -6),
                            textcoords="offset points", fontsize=5.5, color=INK)
    ax.text(59, 56.5, "$y=x$", color=INK2, fontsize=6, ha="left")
    ax.set_xlabel("FLEURS test WER (%)")
    ax.set_ylabel("Clean Common Voice WER (%)")
    ax.set_xlim(45, 105)
    ax.set_ylim(55, 105)
    ax.legend(loc="upper left", fontsize=6, handletextpad=0.3)
    fig.tight_layout(pad=0.3)
    fig.savefig(figdir / "fig_cv.pdf")
    plt.close(fig)

    # 3. F1 learning curves: train vs valid accuracy.
    fig, ax = plt.subplots(figsize=(3.35, 1.9))
    cols5 = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
    for lang, c in zip(LANGS, cols5):
        cur = curves.get(lang, {})
        ep = [e for e in range(1, 21) if (e, "valid") in cur and (e, "train") in cur]
        ax.plot(ep, [cur[e, "train"][0] for e in ep], color=c, lw=1, ls="--")
        ax.plot(ep, [cur[e, "valid"][0] for e in ep], color=c, lw=1.6, label=LANG_NAME[lang])
    ax.plot([], [], color=INK2, lw=1, ls="--", label="train")
    ax.plot([], [], color=INK2, lw=1.6, label="dev")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Token accuracy")
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.legend(ncol=4, fontsize=5.5, loc="lower right", handlelength=1.5, columnspacing=0.8)
    fig.tight_layout(pad=0.3)
    fig.savefig(figdir / "fig_f1_curves.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
