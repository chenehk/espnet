#!/usr/bin/env python3
"""Unit tests for the Granary VoxPopuli span preparation.

The window count is the one that sets the GPU budget, so it is checked
against a transcription of the loop in ``s2t_align.CTCSegmentation.get_lpz``
rather than against itself.
"""
import collections
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from granary_spans import dur_bin, n_buffers, pack, resolve  # noqa: E402

FS = 16000


def windows_like_get_lpz(seconds, buffer_len_in_secs=30.0, context_len_in_secs=2.0):
    """The loop of ``get_lpz``, verbatim in shape, counting its windows."""
    chunk_len_in_secs = buffer_len_in_secs - 2 * context_len_in_secs
    buffer_len = int(FS * buffer_len_in_secs)
    chunk_len = int(FS * chunk_len_in_secs)
    speech = np.zeros(int(round(seconds * FS)), dtype=np.float32)
    speech = np.pad(speech, (int(FS * context_len_in_secs),
                             int(FS * context_len_in_secs)))
    n = 0
    for i in range(0, len(speech), chunk_len):
        cur = speech[i:i + buffer_len]
        n += 1
        if len(cur) < buffer_len:
            break
    return n


class TestBufferCount(unittest.TestCase):
    def test_matches_the_decoder_loop(self):
        for secs in [0.5, 1, 5, 10, 21.9, 22.0, 22.1, 25.9, 26.0, 26.1, 28.0,
                     30.0, 40.0, 51.9, 52.0, 52.1, 60.0, 77.9, 78.0, 120.0,
                     600.0, 1175.4]:
            self.assertEqual(n_buffers(secs), windows_like_get_lpz(secs),
                             f"{secs}s at context 2")

    def test_matches_the_decoder_loop_at_the_class_default_context(self):
        # the class default is 4, not the 2 this pipeline uses; the boundary
        # moves from 26 s to 22 s and the test has to follow it
        for secs in [5, 18.0, 21.9, 22.0, 22.1, 28.0, 43.9, 44.0, 44.1, 300.0]:
            self.assertEqual(n_buffers(secs, 30.0, 4.0),
                             windows_like_get_lpz(secs, 30.0, 4.0),
                             f"{secs}s at context 4")

    def test_the_one_window_boundary_is_just_under_the_chunk_length(self):
        # the loop decodes the first short slice as well, so a span padded to
        # exactly one window costs two
        self.assertEqual(n_buffers(25.99), 1)
        self.assertEqual(n_buffers(26.0), 2)
        self.assertEqual(n_buffers(51.99), 2)
        self.assertEqual(n_buffers(52.0), 3)

    def test_rejects_a_context_that_leaves_no_chunk(self):
        with self.assertRaises(ValueError):
            n_buffers(10.0, 30.0, 15.0)


class TestResolve(unittest.TestCase):
    AFP = ("data_de_voxpopuli_audios__new_data_SSL_multilingual_voxpopuli_de_"
           "20110316-0900-COMMITTEE-ITRE_de_108.flac")

    def record(self, **over):
        r = {"audio_filepath": self.AFP, "duration": 26.95, "tn_raw": "Hallo Welt",
             "itn_raw": "Hallo Welt", "high_quality": True}
        r.update(over)
        return r

    def setUp(self):
        self.segs = {"20110316-0900-COMMITTEE-ITRE_de\x00108": (12.5, 39.45)}
        self.events = {"20110316-0900-COMMITTEE-ITRE_de"}

    def test_resolves_to_the_local_offsets_not_granarys_duration(self):
        d = collections.Counter()
        row = resolve(self.record(), self.segs, self.events, d)
        self.assertEqual(row["seg_id"], "20110316-0900-COMMITTEE-ITRE_de_108")
        self.assertEqual((row["start"], row["end"]), (12.5, 39.45))
        self.assertEqual(row["year"], "2011")
        self.assertEqual(row["segno"], 108)
        self.assertTrue(row["high_quality"])
        self.assertEqual(d, {})

    def test_each_failure_is_counted_separately(self):
        d = collections.Counter()
        self.assertIsNone(resolve(self.record(audio_filepath="nonsense.wav"),
                                  self.segs, self.events, d))
        self.assertIsNone(resolve(self.record(), {}, self.events, d))
        self.assertIsNone(resolve(self.record(), self.segs, set(), d))
        self.assertIsNone(resolve(self.record(tn_raw="   "), self.segs, self.events, d))
        self.assertEqual(dict(d), {"unparsed_key": 1, "not_in_local_index": 1,
                                   "event_audio_missing": 1, "empty_tn_raw": 1})


class TestResolveImproved(unittest.TestCase):
    AFP = ("data_de_voxpopuli_improved_voxpopuli_wavs_20181001-0900-PLENARY-de_"
           "20181001-20:34:20_14.wav")
    STEM = "20181001-0900-PLENARY-de_20181001-20:34:20_14"

    def record(self, **over):
        r = {"audio_filepath": self.AFP, "duration": 7.5, "tn_raw": "Guten Tag",
             "itn_raw": "Guten Tag", "high_quality": False}
        r.update(over)
        return r

    def test_the_file_is_the_span(self):
        d = collections.Counter()
        row = resolve(self.record(), {}, {self.STEM}, d, "de", "voxpopuli_improved")
        self.assertEqual(row["seg_id"], self.STEM)
        self.assertTrue(row["whole_file"])
        self.assertEqual((row["start"], row["end"]), (0.0, 7.5))
        self.assertEqual(row["audio"],
                         "_transcribed_data/de/2018/" + self.STEM + ".ogg")
        self.assertEqual(d, {})

    def test_it_needs_no_segment_table(self):
        # the transcribed leaf is not in unlabelled_v2.tsv at all
        d = collections.Counter()
        self.assertIsNotNone(
            resolve(self.record(), {}, {self.STEM}, d, "de", "voxpopuli_improved"))
        self.assertIsNone(
            resolve(self.record(), {}, set(), d, "de", "voxpopuli_improved"))
        self.assertEqual(dict(d), {"event_audio_missing": 1})

    def test_the_unlabelled_parser_is_not_used_for_it(self):
        d = collections.Counter()
        self.assertIsNone(resolve(self.record(), {}, {self.STEM}, d, "de", "voxpopuli"))
        self.assertEqual(dict(d), {"unparsed_key": 1})


class TestResolveNamesItsAudio(unittest.TestCase):
    def test_the_unlabelled_row_points_into_raw_audios(self):
        afp = ("data_de_voxpopuli_audios__new_data_SSL_multilingual_voxpopuli_de_"
               "20110316-0900-COMMITTEE-ITRE_de_108.flac")
        row = resolve({"audio_filepath": afp, "duration": 26.95, "tn_raw": "x"},
                      {"20110316-0900-COMMITTEE-ITRE_de\x00108": (12.5, 39.45)},
                      {"20110316-0900-COMMITTEE-ITRE_de"}, collections.Counter(),
                      "de", "voxpopuli")
        self.assertEqual(
            row["audio"],
            "raw_audios/de/2011/20110316-0900-COMMITTEE-ITRE_de.ogg")
        self.assertFalse(row["whole_file"])


class TestPacking(unittest.TestCase):
    def test_every_event_lands_in_exactly_one_shard(self):
        by_sec = {f"e{i}": float(i % 7 + 1) for i in range(50)}
        bins, load = pack(by_sec, 6)
        placed = [e for b in bins for e in b]
        self.assertEqual(sorted(placed), sorted(by_sec))
        self.assertEqual(len(placed), len(set(placed)))
        self.assertAlmostEqual(sum(load), sum(by_sec.values()))

    def test_the_bins_come_out_close_to_even(self):
        by_sec = {f"e{i}": float(1 + (i * 37) % 100) for i in range(400)}
        _, load = pack(by_sec, 8)
        self.assertLess((max(load) - min(load)) / (sum(load) / 8), 0.02)

    def test_packing_is_deterministic_across_equal_lengths(self):
        by_sec = {f"e{i}": 10.0 for i in range(20)}
        self.assertEqual(pack(by_sec, 4)[0], pack(dict(reversed(list(
            by_sec.items()))), 4)[0])


class TestDurationBins(unittest.TestCase):
    def test_the_window_boundaries_are_bin_edges(self):
        self.assertNotEqual(dur_bin(25.9), dur_bin(26.1))
        self.assertNotEqual(dur_bin(51.9), dur_bin(52.1))

    def test_every_length_lands_in_a_bin(self):
        for s in [0.0, 0.1, 25.999, 26.0, 1e5]:
            self.assertIsInstance(dur_bin(s), int)


if __name__ == "__main__":
    unittest.main()
