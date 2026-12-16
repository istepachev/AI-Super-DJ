"""Synthetic stereo sources with known, deliberately displaced offbeats."""
import unittest

import numpy as np

from superdj.sample_locked_deck import locate_preserved_attack, lock_attack_samples
from superdj.subdivision_timing import align_eighths, measure_eighths, paired_eighths
from superdj.subdivision_timing import _consistent_lag, align_review_grid, measure_review_grid, review_eighth_pairs
from superdj.subdivision_timing import review_grid_offsets


def fixture(rate, reverse=False, swing=0, layer=False):
    rng = np.random.default_rng(945)
    n = 12
    phase = np.arange(n*4+1)/4
    bend = (-1 if reverse else 1)*.003
    controls = np.rint(rate*(.1 + .48*phase + bend*phase**2)).astype(int)
    quarters = [dict(index=i, target=int(t), offset=0, source_front=round(rate*(.1+.5*i)),
                     method="bright") for i, t in enumerate(controls[:-1:4])]
    src = np.zeros((rate*7, 2), dtype=np.float32)
    dst = np.zeros_like(src)
    offsets = [-169, 438, -110, -13, 96, 64, 0, 7, 130, -26, 4, -90]
    for i, (q, target) in enumerate(zip(quarters, controls[2::4])):
        a = q["source_front"] + rate//4 + swing
        b = target + offsets[i]
        for track, t in [(src, q["source_front"]), (dst, q["target"])]:
            track[t:t+24, :] = .12
        noise = rng.choice([-.06, .06], size=round(.018*rate))
        if layer:
            noise[round(.003*rate):round(.0064*rate)] = 0
            noise[round(.0064*rate):] *= 5
        stereo = np.column_stack((noise, -noise))
        src[a:a+len(noise)] = stereo
        dst[b:b+len(noise)] = stereo
    return src, dst, quarters, controls, offsets


class SubdivisionTests(unittest.TestCase):
    def test_large_native_displacement_needs_explicit_review_and_stable_lag(self):
        src, dst, q, frames, off = fixture(44100, swing=-383)
        default = measure_review_grid(src, dst, q, frames, 120, 44100)
        with self.assertRaises(ValueError):
            align_review_grid(dst, default, frames, [2], 44100, lock_attack_samples)
        rows = measure_review_grid(src, dst, q, frames, 120, 44100, recover_repeats=[2])
        self.assertTrue(rows[2]["consistent_lag"])
        self.assertEqual(rows[2]["offset"], off[0])
        result, _ = align_review_grid(dst, rows, frames, [2], 44100, lock_attack_samples)
        post = measure_review_grid(src, result, q, frames, 120, 44100, recover_repeats=[2])
        self.assertEqual(post[2]["offset"], 0)
        self.assertEqual(rows[2]["source_front"], post[2]["source_front"])
        self.assertEqual(post[6], default[6])
        with self.assertRaises(ValueError):
            measure_review_grid(src, dst, q, frames, 120, 44100, recover_repeats=[4])

    def test_solo_offset_is_visible_without_an_opposite_attack(self):
        src, dst, q, frames, _ = fixture(44100)
        a = measure_review_grid(src, dst, q, frames, 120, 44100)
        b = measure_review_grid(src*0, dst*0, q, frames, 120, 44100)
        self.assertIsNone(review_eighth_pairs(a, b)[2]["a_minus_b"])
        self.assertEqual(review_grid_offsets(a, [10, 26, 46]), {10: -110})
        self.assertFalse(review_grid_offsets(b, [10]))
        with self.assertRaises(ValueError):
            review_grid_offsets(a, [50])
        y, _ = align_review_grid(dst, a, frames, [10], 44100, lock_attack_samples)
        checked = measure_review_grid(src, y, q, frames, 120, 44100)
        self.assertEqual(checked[10]["offset"], 0)
        self.assertEqual(checked[14]["offset"], a[14]["offset"])

    def test_accent_change_can_bound_a_search_but_cannot_supply_a_hit(self):
        src, dst, q, frames, off = fixture(44100)
        for row in q[6:]:
            row["source_front"] += 46
        self.assertEqual(measure_eighths(src, dst, q, frames, 120, 44100)[5]["method"], "unknown_phase")
        observed = measure_review_grid(src, dst, q, frames, 120, 44100)
        self.assertEqual(observed[22]["offset"], off[5])
        self.assertIsNone(observed[46]["offset"])
        self.assertIsNone(measure_review_grid(src, dst*0, q, frames, 120, 44100)[22]["offset"])
        for row in q[6:]:
            row["competing_offset"] = 46
        self.assertIsNone(measure_review_grid(src, dst, q, frames, 120, 44100)[22]["offset"])

    def test_recover_masked_repeat_requires_other_bars_and_a_real_transfer(self):
        rng = np.random.default_rng(815)
        rate = 44100
        frames = np.rint(rate*(.1 + np.arange(81)/8)).astype(int)
        q = [dict(index=i, target=int(k), source_front=int(k), offset=0, method="bright")
             for i, k in enumerate(frames[:-1:4])]
        src = np.zeros((frames[-1]+rate, 2), np.float32)
        dst = np.zeros_like(src)
        pulse = rng.normal(0, .057, (860, 2))
        slot = 38
        t = frames[slot]
        for x in frames[2::4]:
            src[x+11:x+871] = pulse
            dst[x+174:x+1034] = pulse
        bed = rng.normal(0, .09, (4000, 2))
        src[t-2000:t+2000] += bed
        dst[t-1837:t+2163] += bed

        def audit(audio):
            return measure_review_grid(src, audio, q, frames, 120, rate, recover_repeats=[slot])

        self.assertIsNone(measure_review_grid(src, dst, q, frames, 120, rate)[slot]["offset"])
        a = audit(dst)
        self.assertEqual(a[slot]["offset"], 174)
        self.assertGreaterEqual(a[slot]["supporting_bars"], 3)
        y, _ = align_review_grid(dst, a, frames, [slot], rate, lock_attack_samples)
        self.assertEqual(audit(y)[slot]["offset"], 0)
        y[t-2000:t+2000] = 0
        self.assertIsNone(audit(y)[slot]["offset"])
        src[frames[12*4]:] = 0
        self.assertIsNone(audit(dst)[slot]["offset"])

    def test_competing_attack_cannot_certify_a_weak_match(self):
        rng = np.random.default_rng(16)
        for rate in (44100, 48000):
            source = np.zeros((3400, 2))
            deck = np.zeros_like(source)
            mid = len(deck)//2
            pulse = rng.normal(0, .03, (640, 2))
            source[mid:mid+len(pulse)] = pulse
            deck[mid-380:mid-380+len(pulse)] = pulse
            self.assertTrue(_consistent_lag(source, deck, mid, -380, rate))
            self.assertFalse(_consistent_lag(source, deck, mid, -370, rate))
            # A second identical front makes the short templates ambiguous
            # even if a longer template could distinguish the tails.
            deck[mid+330:mid+330+140] = pulse[:140]
            self.assertFalse(_consistent_lag(source, deck, mid, -380, rate))

    def test_native_displacement_does_not_hide_added_error(self):
        for rate in (44100, 48000):
            for reverse in (False, True):
                src, dst, q, frames, off = fixture(rate, reverse, swing=-170)
                rows = measure_review_grid(src, dst, q, frames, 120, rate)
                self.assertEqual(rows[10]["native_offset"], -170)
                self.assertEqual(rows[10]["offset"], off[2])
                self.assertGreater(rows[10]["added_offset"], 0)
                frozen, edits = align_review_grid(dst, rows, frames, [], rate, lock_attack_samples)
                self.assertTrue(np.array_equal(frozen, dst))
                self.assertFalse(edits)
                out, edits = align_review_grid(dst, rows, frames, [10], rate, lock_attack_samples)
                checked = measure_review_grid(src, out, q, frames, 120, rate)
                self.assertEqual(checked[10]["offset"], 0)
                self.assertTrue(np.array_equal(out[:edits[0]["start"]], dst[:edits[0]["start"]]))
                self.assertTrue(np.array_equal(out[edits[0]["end"]:], dst[edits[0]["end"]:]))
                self.assertEqual(checked[14]["offset"], off[3])
                pairs = review_eighth_pairs(rows, checked)
                self.assertEqual(len(pairs), len(q))
                self.assertEqual(pairs[2]["a_minus_b"], off[2])
                self.assertIsNone(pairs[-1]["a_minus_b"])

    def test_sixteenths_on_both_sides_of_the_same_eighth(self):
        rate = 44100
        src, dst, q, frames, _ = fixture(rate)
        rng = np.random.default_rng(42)
        for slot, lag in [(9, 422), (11, -338)]:
            p = rng.choice([-.12, .12], size=(680, 2))
            start = round(q[2]["source_front"]+(slot-8)*rate/8)+160
            src[start:start+len(p)] = p
            dst[frames[slot]+lag:frames[slot]+lag+len(p)] = p
        rows = measure_review_grid(src, dst, q, frames, 120, rate)
        y, edits = align_review_grid(dst, rows, frames, [9, 10, 11], rate, lock_attack_samples)
        self.assertEqual(len(edits), 3)
        for first, second in zip(edits, edits[1:]):
            self.assertLessEqual(first["end"], second["start"])
        checked = measure_review_grid(src, y, q, frames, 120, rate)
        self.assertEqual([checked[k]["offset"] for k in (9, 10, 11)], [0, 0, 0])
        for t in (frames[8], frames[12]):
            self.assertTrue(np.array_equal(y[t-3500:t+3500], dst[t-3500:t+3500]))

    def test_singles_unknowns_and_protected_quarters(self):
        src, dst, q, frames, _ = fixture(44100)
        a = measure_review_grid(src, dst, q, frames, 120, 44100)
        silent = measure_review_grid(src*0, dst*0, q, frames, 120, 44100)
        pairs = review_eighth_pairs(a, silent)
        self.assertTrue(all(row["a_minus_b"] is None for row in pairs))
        for rows, slot in ((a, 4), (silent, 6), (a, 46)):
            with self.assertRaises(ValueError):
                align_review_grid(dst, rows, frames, [slot], 44100, lock_attack_samples)
        with self.assertRaises(ValueError):
            review_eighth_pairs(a, {s: t for s, t in silent.items() if s != 2})

    def test_quiet_quarter_requires_two_way_evidence(self):
        src, dst, q, frames, _ = fixture(44100)
        for i in [3, 5]:
            t, u = q[i]["source_front"], int(frames[4*i])
            q[i].update(method="unobserved", source_front=None, offset=None)
            src[t:t+24] = 0
            dst[u:u+24] = 0
            if i == 3:
                wave = np.random.default_rng(12).choice([-.013, .013], size=(650, 2))
                src[t-79:t-79+len(wave)] = wave
                dst[u+76:u+76+len(wave)] = wave
        rows = measure_review_grid(src, dst, q, frames, 120, 44100)
        self.assertEqual(rows[12]["offset"], 76)
        self.assertTrue(rows[12]["bidirectional"])
        self.assertIsNone(rows[20]["offset"])
        y, _ = align_review_grid(dst, rows, frames, [12], 44100, lock_attack_samples)
        post = measure_review_grid(src, y, q, frames, 120, 44100)
        self.assertEqual(post[12]["offset"], 0)
        self.assertIsNone(post[20]["offset"])

    def test_both_ramps_stereo_and_leading_layer(self):
        for rate in (44100, 48000):
            for reverse in (True, False):
                for layer in (False, True):
                    src, dst, q, frames, offsets = fixture(rate, reverse, layer=layer)
                    original = dst.copy()
                    rows = measure_eighths(src, dst, q, frames, 120, rate)
                    self.assertEqual([r["offset"] for r in rows[:-1]], offsets[:-1])
                    # The end of the clip is a boundary without a measured
                    # quarter to the right. Do not extrapolate evidence.
                    self.assertEqual(rows[-1]["method"], "unknown_phase")
                    self.assertIsNone(rows[-1]["offset"])
                    self.assertNotEqual(frames[2], round((frames[0]+frames[4])/2))
                    result, edits = align_eighths(dst, rows, frames, rate, lock_attack_samples)
                    self.assertEqual(len(edits), sum(bool(s) for s in offsets[:-1]))
                    self.assertTrue(np.array_equal(result[frames[-5]:], dst[frames[-5]:]))
                    self.assertTrue(np.array_equal(original, dst))
                    for row in rows[:-1]:
                        target = row["target"]
                        start = target + row["offset"]
                        reference = dst[start-350:start+350]
                        self.assertEqual(locate_preserved_attack(result, reference, target, 500), target)
                    for j, k in enumerate(frames):
                        if j % 4 != 2:
                            self.assertTrue(np.array_equal(result[k-500:k+500], dst[k-500:k+500]))
                    checked = measure_eighths(src, result, q, frames, 120, rate)
                    self.assertTrue(all(r["offset"] == 0 for r in checked[:-1]))
                    self.assertIsNone(checked[-1]["offset"])

    def test_swing_missing_and_unpaired_do_not_move(self):
        src, dst, q, frames, _ = fixture(44100, swing=240)
        swing = measure_eighths(src, dst, q, frames, 120, 44100)
        self.assertTrue(all(r["method"] == "native_displacement" for r in swing[:-1]))
        self.assertIsNone(swing[-1]["offset"])
        src, _, _, _, _ = fixture(44100)
        rows = measure_eighths(src, dst, q, frames, 120, 44100)
        empty = measure_eighths(src*0, dst, q, frames, 120, 44100)
        for other in (swing, empty):
            left, right = paired_eighths(rows, other)
            for table in (left, right):
                y, edits = align_eighths(dst, table, frames, 44100, lock_attack_samples)
                self.assertEqual(edits, [])
                self.assertTrue(np.array_equal(y, dst))
        self.assertEqual(rows[0]["offset"], -169)

    def test_alternating_phase_and_inadequate_evidence(self):
        src, dst, q, frames, offsets = fixture(44100)
        for row in q[1::2]:
            row["source_front"] -= 265
        rows = measure_eighths(src, dst, q, frames, 120, 44100)
        self.assertEqual(rows[4]["offset"], offsets[4])
        for row in q:
            row["competing_offset"] = 20
        rows = measure_eighths(src, dst, q, frames, 120, 44100)
        self.assertTrue(all(r["offset"] is None for r in rows))

    def test_corrupt_clocks_transfer_and_audio_fail_closed(self):
        src, dst, q, frames, _ = fixture(44100)
        rows = measure_eighths(src, dst, q, frames, 120, 44100)
        with self.assertRaises(ValueError):
            measure_eighths(src, dst, q, frames+1, 120, 44100)
        with self.assertRaises(ValueError):
            paired_eighths(rows, [*rows[:-1], dict(rows[-1], target=2)])
        with self.assertRaises(ValueError):
            align_eighths(dst, rows, frames, 44100, lambda x, *a, **k: (x, []))
        dst[frames[2]] = np.nan
        with self.assertRaises(ValueError):
            measure_eighths(src, dst, q, frames, 120, 44100)
