#!/usr/bin/env python3
"""Unit tests for the Granary v2 -> local-corpus key parsers.

Every ``audio_filepath`` below was copied out of the published manifests.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from granary_keys import librilight_key, voxpopuli_improved_key, voxpopuli_key  # noqa: E402


class TestVoxPopuli(unittest.TestCase):
    def test_three_staging_prefixes(self):
        cases = {
            # mt: trailing "audios_" after the language
            "data_mt_voxpopuli_audios__new_data_SSL_multilingual_voxpopuli_mt_audios_"
            "20170301-0900-PLENARY-11_mt_10.flac": ("20170301-0900-PLENARY-11_mt", "10", "2017"),
            # de/en: no trailing "audios_"
            "data_de_voxpopuli_audios__new_data_SSL_multilingual_voxpopuli_de_"
            "20110316-0900-COMMITTEE-ITRE_de_108.flac": ("20110316-0900-COMMITTEE-ITRE_de", "108", "2011"),
            # lt: a different staging directory entirely
            "data_lt_voxpopuli_processed_audios_20180228-0900-PLENARY-17_lt_33.flac":
                ("20180228-0900-PLENARY-17_lt", "33", "2018"),
            # an event id with no numeric suffix
            "data_mt_voxpopuli_audios__new_data_SSL_multilingual_voxpopuli_mt_audios_"
            "20100112-1031-SPECIAL_mt_12.flac": ("20100112-1031-SPECIAL_mt", "12", "2010"),
            # an event id that contains "_" itself
            "data_mt_voxpopuli_audios__new_data_SSL_multilingual_voxpopuli_mt_audios_"
            "20130218-1406-SPECIAL-20130218-1406-SPECIAL-CONFERENCE_OF_PRESIDENTS_mt_115.flac":
                ("20130218-1406-SPECIAL-20130218-1406-SPECIAL-CONFERENCE_OF_PRESIDENTS_mt",
                 "115", "2013"),
        }
        for afp, want in cases.items():
            self.assertEqual(voxpopuli_key(afp), want, afp)

    def test_rejects_other_corpora(self):
        self.assertIsNone(voxpopuli_key("data_de_mls_train_audio_2422_3121_2422_3121_001735.wav"))
        self.assertIsNone(voxpopuli_key(
            "data_en_librilight_libri_light_unlab_60k_seg_large_10996_12297_"
            "rgingersollvol10legal_20_ingersoll_64kb_0007.flac"))
        self.assertIsNone(voxpopuli_key(
            "data_hr_voxpopuli_improved_20150521-0900-PLENARY-3-hr_20150521-09:25:58_4.wav"))


class TestVoxPopuliImproved(unittest.TestCase):
    def test_both_staging_prefixes(self):
        self.assertEqual(
            voxpopuli_improved_key(
                "data_hr_voxpopuli_improved_20150521-0900-PLENARY-3-hr_20150521-09:25:58_4.wav"),
            ("20150521-0900-PLENARY-3-hr_20150521-09:25:58_4", "2015"))
        self.assertEqual(
            voxpopuli_improved_key(
                "data_en_voxpopuli_improved_voxpopuli_wavs_20181001-0900-PLENARY-en_"
                "20181001-20:34:20_14.wav"),
            ("20181001-0900-PLENARY-en_20181001-20:34:20_14", "2018"))

    def test_polish_uses_hyphens_in_the_timestamp(self):
        # Only the Polish leaf writes the time with "-"; on disk it is ":".
        self.assertEqual(
            voxpopuli_improved_key(
                "data_pl_voxpopuli_improved_train_voxpopuli_2011_"
                "20110309-0900-PLENARY-11-pl_20110309-12-05-36_17.wav"),
            ("20110309-0900-PLENARY-11-pl_20110309-12:05:36_17", "2011"))


class TestLibriLight(unittest.TestCase):
    def test_plain_and_part_suffixed(self):
        self.assertEqual(
            librilight_key("data_en_librilight_libri_light_unlab_60k_seg_large_10996_12297_"
                           "rgingersollvol10legal_20_ingersoll_64kb_0007.flac"),
            ("large", "10996", "12297", "rgingersollvol10legal_20_ingersoll_64kb", "0007"))
        self.assertEqual(
            librilight_key("data_en_librilight_libri_light_unlab_60k_seg_large_7448_6991_"
                           "gorgias_05_64kb_0008_p01.flac"),
            ("large", "7448", "6991", "gorgias_05_64kb", "0008"))


if __name__ == "__main__":
    unittest.main()
