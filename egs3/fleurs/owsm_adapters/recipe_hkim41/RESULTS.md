# hkim41 — results so far (2026-11-18, updated with LID routing)

Completed work by hkim41 in `recipe_hkim41/`. Every number below comes from a finished
job; the source file and job IDs are listed per section. All FLEURS numbers: test split,
beam 1, recipe normalizer (`src.inference.normalize_text`) unless stated.
Model: `espnet/owsm_v4_base_102M` (101,920,292 params).

Contents: 1. Reproduction of published OWSM v4 numbers · 2. Normalizer comparison ·
3. F2 partial fine-tuning · 4. Forgetting check · 5. OWSM training hours ·
6. ML-SUPERB 2.0 check · 7. LID routing · 8. Decisions for the team.

## 1. Reproduction of published OWSM v4 base numbers (Phase 0) — done

Targets from arXiv 2506.00338 (base model, greedy). Jobs: `exp/p0_jobs.txt`
(smoke 23875221, MLS 23875222–29, LID 23875230–33).

**MLS test, WER** (full test sets, 17,702 utts; `exp/mls_repro/<iso>/metrics.json`,
`tools/decode_mls.py`)

| | eng | deu | nld | fra | spa | ita | por | pol |
|---|---|---|---|---|---|---|---|---|
| ours | 11.71 | 15.94 | 22.81 | 17.76 | 11.60 | 23.45 | 18.88 | 31.48 |
| paper | 11.6 | 15.9 | 23.1 | 17.6 | 11.6 | 23.3 | 18.9 | 31.5 |

All within 0.3 absolute → decoding config, language tokens and normalization are right.

**FLEURS LID** (OWSM `Speech2Language`, 102 langs, 77,810 utts; `exp/fleurs_lid/*.tsv`,
`tools/fleurs_lid.py`): utterance accuracy **79.70%** (paper 80.1%), macro 77.24%.
47 langs ≥ 95%, 15 langs < 50%. Errors are mostly close pairs: af_za→nld (0%),
mk_mk→bul (0%), fil_ph→ceb (0.5%), ast_es→glg (2.1%), ur_pk→hin (2.7%).

| | ar_eg | mt_mt | ga_ie | mn_mn | da_dk | en_us | es_419 | de_de |
|---|---|---|---|---|---|---|---|---|
| LID acc (%) | 96.96 | 96.11 | 97.39 | 96.94 | 89.25 | 100.0 | 99.67 | 98.96 |
| top confusion | som | ita | cym | kir | ltz | – | glg | ltz |

## 2. Normalizer comparison (Phase 0 "fix the metric") — done

Job 23875236 (CPU), `exp/rescore_normalizers.tsv`, `tools/rescore.py` + `tools/textnorm.py`.
Re-scored B0 (102 langs) and F2 (30 runs) with recipe / Whisper-basic / Whisper-English.

- Recipe vs Whisper-basic WER: mean difference 0.03 over 132 runs. |diff| > 2 only for
  5 B0 langs: lb_lu +5.46, fa_ir +4.18, uz_uz +3.96, om_et −3.24, lg_ug −2.29.
- F2 variant means change by ≤ 0.07 and their ranking is unchanged.
- Whisper-English normalizer: en_us 12.63 → 11.51; MLS eng 11.71 → 11.56.
- Conclusion: the normalizer choice does not change any conclusion so far. Open question
  (sjin2's call): WER vs CER for scripts without word spaces.

## 3. F2 partial fine-tuning — done (5 langs × 6 variants)

Same budget as F1 (FLEURS train, 20 epochs, lr 1e-4 untuned, batch_bins 3M,
`valid.acc.ave_3best.pth`); one run each. Jobs `exp/f2_jobs.txt`, per-variant tables
`exp/f2_<variant>.tsv`. 30 runs, 15.3 GPU-h total. F1 = sjin2's full FT (from PLAN.md).

**FLEURS test WER**

| system | trainable params | ar_eg | mt_mt | ga_ie | mn_mn | da_dk | mean |
|---|---|---|---|---|---|---|---|
| B0 (pretrained) | 0 | 117.96 | 105.98 | 102.40 | 93.31 | 93.00 | 102.53 |
| F1 full FT (sjin2) | 101.9M | 43.00 | 35.99 | 63.84 | 46.93 | 52.13 | 48.38 |
| enc3 `encoder.encoders.[345]` | 12.6M | 49.74 | 44.19 | 71.08 | 57.11 | 58.48 | 56.12 |
| enc2 `encoder.encoders.[45]` | 8.4M | 55.40 | 52.68 | 74.43 | 61.98 | 66.07 | 62.11 |
| dec `decoder.*` | 52.7M | 59.58 | 52.92 | 75.00 | 67.62 | 70.34 | 65.09 |
| dec2 `decoder.decoders.[45]` | 4.7M | 64.64 | 63.83 | 81.02 | 70.60 | 75.18 | 71.05 |
| head `decoder.output_layer`, `ctc.ctc_lo` | 38.5M | 60.52 | 71.45 | 81.73 | 71.67 | 77.70 | 72.61 |
| xattn `decoder.decoders.*.src_attn` | 3.5M | 65.81 | 68.32 | 83.10 | 75.62 | 77.45 | 74.06 |

Encoder top blocks are the most parameter-efficient place to adapt: enc2 (8.4M) beats
dec (52.7M) and head (38.5M).

## 4. Forgetting check (F2 checkpoints on en_us / es_419 / de_de) — done (87/90)

Jobs `exp/fgt_jobs.txt` (23871605–35), `run_fgt.sbatch`, outputs
`exp/<run>/inference_fgt_<lang>/metrics.json`, summary `exp/fgt_summary.tsv`.
3 de_de decodes hit the 2 h limit (dec/mn_mn, head/ar_eg, head/mn_mn).

**Mean WER over the 5 target-language checkpoints**

| variant | en_us | es_419 | de_de | target mean (§3) |
|---|---|---|---|---|
| B0 | 12.63 | 9.44 | 17.36 | 102.53 |
| xattn | 12.99 | 10.00 | 19.32 | 74.06 |
| dec2 | 13.61 | 10.39 | 19.48 | 71.05 |
| enc2 | 15.09 | 12.47 | 24.23 | 62.11 |
| enc3 | 17.92 | 13.94 | 32.06 | 56.12 |
| dec | 291.39 | 199.49 | 164.33 (4/5) | 65.09 |
| head | 257.46 | 210.24 | 141.07 (3/5) | 72.61 |

- Variants that train `decoder.output_layer` (dec, head) collapse on other languages:
  outputs become repetition loops (e.g. `a sl a sl a sl …`). The 3 timeouts are on these
  same checkpoints, most likely for the same reason (not inspected).
- Among the rest there is a clear trade-off: enc3 adapts best but de_de goes 17.36 → 32.06;
  xattn/dec2 barely forget but adapt least.

<details><summary>Per-checkpoint WER</summary>

| variant | ckpt | en_us | es_419 | de_de |
|---|---|---|---|---|
| enc2 | ar_eg | 13.68 | 10.69 | 19.55 |
| enc2 | mt_mt | 15.66 | 14.69 | 26.22 |
| enc2 | ga_ie | 16.39 | 12.68 | 24.86 |
| enc2 | mn_mn | 14.63 | 12.34 | 21.51 |
| enc2 | da_dk | 15.08 | 11.95 | 29.02 |
| enc3 | ar_eg | 14.87 | 11.20 | 21.27 |
| enc3 | mt_mt | 16.53 | 18.15 | 31.46 |
| enc3 | ga_ie | 26.72 | 15.15 | 35.91 |
| enc3 | mn_mn | 15.39 | 12.75 | 24.42 |
| enc3 | da_dk | 16.10 | 12.44 | 47.26 |
| dec | ar_eg | 452.78 | 365.32 | 259.08 |
| dec | mt_mt | 127.17 | 101.59 | 106.86 |
| dec | ga_ie | 214.32 | 108.29 | 198.98 |
| dec | mn_mn | 564.54 | 326.49 | timeout |
| dec | da_dk | 98.15 | 95.76 | 92.41 |
| dec2 | ar_eg | 12.76 | 10.04 | 20.51 |
| dec2 | mt_mt | 13.52 | 11.18 | 19.59 |
| dec2 | ga_ie | 13.22 | 10.55 | 18.81 |
| dec2 | mn_mn | 14.42 | 10.04 | 18.71 |
| dec2 | da_dk | 14.13 | 10.13 | 19.79 |
| xattn | ar_eg | 12.72 | 9.67 | 17.79 |
| xattn | mt_mt | 13.28 | 10.34 | 19.87 |
| xattn | ga_ie | 12.91 | 10.21 | 21.34 |
| xattn | mn_mn | 12.70 | 9.68 | 17.83 |
| xattn | da_dk | 13.33 | 10.12 | 19.77 |
| head | ar_eg | 496.21 | 442.77 | timeout |
| head | mt_mt | 170.91 | 111.47 | 143.41 |
| head | ga_ie | 183.46 | 122.92 | 169.81 |
| head | mn_mn | 331.89 | 248.29 | timeout |
| head | da_dk | 104.85 | 125.73 | 109.98 |

</details>

## 5. OWSM v4 training hours per language — done (lower bound)

`exp/owsm_train_hours.tsv` (102 langs), `tools/owsm_train_hours.py`. Per-language OWSM
hours are not published, so `known_h` = FLEURS train + CV 13 validated + YODAS (0.10
stats); MLS/VoxPopuli/Babel/OpenSLR coverage is flagged without hours. Data filed under a
sibling token (e.g. swh vs swa) is not counted.

| | ga_ie | mt_mt | mn_mn | da_dk | ar_eg |
|---|---|---|---|---|---|
| FLEURS h | 12.12 | 9.91 | 11.53 | 7.50 | 6.05 |
| CV13 h | 4.98 | 8.40 | 12.78 | 10.42 | 88.79 |
| YODAS h | 0.00 | 0.00 | 0.42 | 13.02 | 89.22 |
| known_h | 17.10 | 18.31 | 24.73 (+Babel) | 30.94 | 184.06 |

## 6. ML-SUPERB 2.0 eval set — checked, not built (team decision pending)

- `corpora/mlsuperb_7th` is the original ML-SUPERB release, not 2.0; no README/licence on disk.
- ML-SUPERB 2.0 test is hidden (challenge server, arXiv 2509.07139); only train/dev/dev_dialect
  are public (HF `espnet/ml_superb_hf`, no licence on the card). Licences are per source corpus.
- For our 5 targets the 10-min test sets are small and mostly overlap what we have:
  fleurs 41–56 utts (FLEURS test audio — a subset of what we already score),
  commonvoice 108–182 (older CV, likely in OWSM's training data; unchecked),
  LAD/gle 181, NST/dan 117 (new domains; licence not yet checked).

## 7. LID-routed adaptation (Phase 4) — done (simulated)

Interactive CPU job 24126616 (4.5 min; `exp/interactive-lidroute.log`), `tools/lid_route.py`
→ `exp/lid_route.tsv` (82 rows: F2 30, F1 5, adapters 45, 2 smoke runs). Batch copy 24083167
was cancelled before it started.

Rule: an utterance goes to the language-L system iff OWSM LID top-1 = L (§1), else B0.
Built from existing per-utterance decodes, nothing re-decoded. Caveats: B0 fallback
hypotheses were decoded with the gold language token (a real router would prompt B0 with
the predicted one); a target utterance misclassified as another target falls back to B0
instead of that target's system.

**Forgetting is removed entirely.** 0 of the en_us (647), es_419 (908) and de_de (862) test
utterances are classified as any of the 5 target languages, so with routing every F2
checkpoint gives exactly B0 on them (12.63 / 9.44 / 17.36), including dec and head whose
unrouted WER is 92–565.

**Cost on the target languages**: the misrouted share (ar 3.0%, mt 3.9%, ga 2.6%, mn 3.1%,
da 10.8%) is decoded by B0, which raises the mean WER by about 1–2.3:

| system | mean WER, oracle language | mean WER, LID-routed | da_dk oracle → routed |
|---|---|---|---|
| F1 full FT (sjin2) | 48.38 | 50.63 | 52.13 → 55.64 |
| adapter lora_all_r8 | 50.16 | 52.30 | 54.72 → 58.04 |
| adapter houlsby_ffn_b128 | 50.39 | 52.59 | 52.91 → 56.46 |
| adapter houlsby_ffn_b64 | 53.15 | 55.26 | 55.42 → 58.74 |
| F2 enc3 | 56.12 | 58.01 | 58.48 → 61.47 |
| adapter houlsby_enc_b64 | 56.34 | 58.27 | 60.14 → 63.00 |
| adapter houlsby_ffn_b32 | 56.60 | 58.57 | 59.50 → 62.42 |
| F2 enc2 | 62.11 | 63.51 | 66.07 → 67.53 |
| adapter lora_qv_r16 | 64.44 | 66.09 | 68.43 → 70.48 |
| F2 dec | 65.09 | 66.21 | 70.34 → 70.57 |
| adapter lora_qv_r8 | 67.68 | 69.27 | 70.12 → 72.21 |
| F2 dec2 | 71.05 | 72.31 | 75.18 → 76.57 |
| adapter lora_qv_r4 | 71.31 | 72.80 | 73.53 → 75.37 |
| adapter houlsby_dec_b64 | 71.74 | 72.91 | 74.66 → 76.23 |
| F2 head | 72.61 | 73.85 | 77.70 → 79.09 |
| F2 xattn | 74.06 | 75.03 | 77.45 → 78.61 |

The ranking of systems does not change. da_dk pays most because its LID accuracy is lowest
(89.25%, confused with ltz). Per-language values are in `exp/lid_route.tsv`.

So with LID routing the forgetting axis drops out and the choice reduces to target WER vs
parameters; F2 dec/head are no longer disqualified by forgetting, only by their target WER.

## In progress / next

- Output-level combination (ROVER / CTC+attention joint decoding), optional prompt tuning.

## 8. Decisions for the team (not taken by hkim41)

- Official metric: keep the recipe normalizer or switch; WER vs CER for unsegmented scripts (sjin2).
- ML-SUPERB: skip / add only LAD-gle + NST-dan / use the public 2.0 dev (§6).
- Using ML-SUPERB or a second clean source for mt/ar as *training* data.

## Tools added (`recipe_hkim41/tools/`)

`textnorm.py` (3 normalizers), `rescore.py`, `decode_mls.py`, `fleurs_lid.py`,
`owsm_train_hours.py`, `lid_route.py`; sbatch wrappers `run_mls`, `run_lid`, `run_fgt`,
`run_rescore`, `run_lid_route`.
