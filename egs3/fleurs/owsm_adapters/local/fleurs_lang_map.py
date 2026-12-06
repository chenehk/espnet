"""Map FLEURS language codes to OWSM v4 language tokens; write a tsv.

First choices follow the codes OWSM trained FLEURS under
(egs2/owsm_v3/s2t1/local/prepare_fleurs.py); OWSM's token list holds some
languages under two codes (zho/cmn, fil/tgl, npi/nep, swh/swa, ori/ory).
"""

import argparse
import glob
import os
import re

# ms_my -> mas is what OWSM used (mas is Maasai's code), so the model knows FLEURS Malay as <mas>.
FLEURS_TO_ISO3 = {
    "af_za": ["afr"], "am_et": ["amh"], "ar_eg": ["ara", "arz"], "as_in": ["asm"],
    "ast_es": ["ast"], "az_az": ["aze"], "be_by": ["bel"], "bg_bg": ["bul"],
    "bn_in": ["ben"], "bs_ba": ["bos"], "ca_es": ["cat"], "ceb_ph": ["ceb"],
    "ckb_iq": ["ckb"], "cmn_hans_cn": ["zho", "cmn"], "cs_cz": ["ces"], "cy_gb": ["cym"],
    "da_dk": ["dan"], "de_de": ["deu"], "el_gr": ["ell"], "en_us": ["eng"],
    "es_419": ["spa"], "et_ee": ["est"], "fa_ir": ["fas", "pes"], "ff_sn": ["ful", "fuc"],
    "fi_fi": ["fin"], "fil_ph": ["fil"], "fr_fr": ["fra"], "ga_ie": ["gle"],
    "gl_es": ["glg"], "gu_in": ["guj"], "ha_ng": ["hau"], "he_il": ["heb"],
    "hi_in": ["hin"], "hr_hr": ["hrv"], "hu_hu": ["hun"], "hy_am": ["hye"],
    "id_id": ["ind"], "ig_ng": ["ibo"], "is_is": ["isl"], "it_it": ["ita"],
    "ja_jp": ["jpn"], "jv_id": ["jav"], "ka_ge": ["kat"], "kam_ke": ["kam"],
    "kea_cv": ["kea"], "kk_kz": ["kaz"], "km_kh": ["khm"], "kn_in": ["kan"],
    "ko_kr": ["kor"], "ky_kg": ["kir"], "lb_lu": ["ltz"], "lg_ug": ["lug"],
    "ln_cd": ["lin"], "lo_la": ["lao"], "lt_lt": ["lit"], "luo_ke": ["luo"],
    "lv_lv": ["lav"], "mi_nz": ["mri"], "mk_mk": ["mkd"], "ml_in": ["mal"],
    "mn_mn": ["mon"], "mr_in": ["mar"], "ms_my": ["mas"], "mt_mt": ["mlt"],
    "my_mm": ["mya"], "nb_no": ["nob", "nor"], "ne_np": ["npi"], "nl_nl": ["nld"],
    "nso_za": ["nso"], "ny_mw": ["nya"], "oc_fr": ["oci"], "om_et": ["orm", "gaz"],
    "or_in": ["ori", "ory"], "pa_in": ["pan"], "pl_pl": ["pol"], "ps_af": ["pus", "pbt"],
    "pt_br": ["por"], "ro_ro": ["ron"], "ru_ru": ["rus"], "sd_in": ["snd"],
    "sk_sk": ["slk"], "sl_si": ["slv"], "sn_zw": ["sna"], "so_so": ["som"],
    "sr_rs": ["srp"], "sv_se": ["swe"], "sw_ke": ["swh"], "ta_in": ["tam"],
    "te_in": ["tel"], "tg_tj": ["tgk"], "th_th": ["tha"], "tr_tr": ["tur"],
    "uk_ua": ["ukr"], "umb_ao": ["umb"], "ur_pk": ["urd"], "uz_uz": ["uzb", "uzn"],
    "vi_vn": ["vie"], "wo_sn": ["wol"], "xh_za": ["xho"], "yo_ng": ["yor"],
    "yue_hant_hk": ["yue"], "zu_za": ["zul"],
}


def owsm_lang_tokens(model_tag):
    snap = os.path.expanduser(f"~/.cache/huggingface/hub/models--{model_tag.replace('/', '--')}/snapshots")
    cfg = sorted(glob.glob(f"{snap}/*/exp/*/config.yaml"))[-1]
    with open(cfg) as f:
        return {m.group(1) for line in f if (m := re.match(r"^\s*-\s+<([a-z]{3})>\s*$", line))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_tag", default="espnet/owsm_v4_base_102M")
    p.add_argument("--fleurs_data", default="/work/hdd/bjdh/sjin2/proj/data/fleurs/data")
    p.add_argument("--out", default="/work/hdd/bjdh/sjin2/proj/data/fleurs/lang_map.tsv")
    args = p.parse_args()

    tokens = owsm_lang_tokens(args.model_tag)
    on_disk = sorted(os.listdir(args.fleurs_data))
    assert set(on_disk) == set(FLEURS_TO_ISO3), set(on_disk) ^ set(FLEURS_TO_ISO3)
    rows, unmatched = [], []
    for lang in on_disk:
        hit = next((c for c in FLEURS_TO_ISO3[lang] if c in tokens), None)
        rows.append((lang, hit or "NONE"))
        if hit is None:
            unmatched.append((lang, FLEURS_TO_ISO3[lang]))
    with open(args.out, "w") as f:
        f.write("fleurs_lang\towsm_lang\n")
        f.writelines(f"{a}\t{b}\n" for a, b in rows)
    print(f"OWSM language tokens: {len(tokens)}; FLEURS languages: {len(on_disk)}; matched: {len(on_disk) - len(unmatched)}")
    print("unmatched:", unmatched)
    print("non-first-choice matches:", [(l, o) for l, o in rows if o != "NONE" and o != FLEURS_TO_ISO3[l][0]])


if __name__ == "__main__":
    main()
