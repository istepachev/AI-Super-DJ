"""Numerical regressions for rises at the same place in different bars."""
from copy import deepcopy
import unittest

import numpy as np

from superdj.review_bar_repeats import refine_bar_repeats, verify_bar_repeats, _joint


class BarRepeats(unittest.TestCase):
    rate = 48000

    def example(self, pos=11, shift=153, *, erase_head=False, flat=False):
        rng = np.random.default_rng(1168)
        target = 32 + pos
        slots = [dict(slot=i, guide=4000+4650*i, event=None) for i in range(128)]
        x = np.zeros((slots[-1]['guide'] + 4000, 2), 'f')
        mask = .025*rng.standard_normal((1600, 2))
        for t in range(pos, len(slots), 16):
            p = slots[t]['guide']
            slots[t].update(frame=p, event=dict(offset=0), reason='multiband')
            if target == t:
                p += shift
            if flat:
                x[p-480:p] = mask[-480:]
            x[p:p+1000] = mask[:1000]
            if erase_head and t == target:
                x[p:p+160] = 0
        return slots, target, x

    @staticmethod
    def export(rows):
        return [dict(slot=t, frame=r.get('frame'), grid=r['guide'],
                     role='drum' if r.get('event') else 'unconfirmed',
                     evidence=r.get('event')) for t, r in enumerate(rows)]

    def check_position(self, pos, shift):
        rows, t, x = self.example(pos, shift)
        saved = deepcopy(rows)
        x.flags.writeable = False
        adjusted = refine_bar_repeats(x, x[1200:], rows, self.rate, drum_start=1200)
        self.assertEqual(rows, saved)
        self.assertEqual([u for u in range(len(rows)) if rows[u] != adjusted[u]], [t])
        change = adjusted[t]['event']['bar_phase']
        self.assertEqual(change['shift'], shift)
        self.assertEqual(adjusted[t]['frame'], rows[t]['frame'] + shift)
        seen = set()
        for split in ('training', 'validation'):
            entries = change['vote'][split]
            self.assertGreaterEqual(len(entries), 3)
            for e in entries:
                self.assertNotEqual(t, e['peer'])
                self.assertEqual(t % 16, e['peer'] % 16)
                self.assertNotIn(e['peer'], seen)
                seen.add(e['peer'])
        self.assertEqual(refine_bar_repeats(x, x, adjusted, self.rate), adjusted)
        baseline = self.example(pos, 0)[2]
        diag = self.export(adjusted)
        out = verify_bar_repeats(x, baseline, diag, self.rate)
        self.assertEqual(out[0]['slot'], t)
        self.assertGreaterEqual(len(out[0]['verified']), 3)
        for peer in out[0]['verified']:
            self.assertEqual(len(peer['comparisons']), 2)
            for match in peer['comparisons']:
                self.assertEqual(match['before']['lag'], shift)
                self.assertEqual(match['after']['lag'], 0)
        return x, baseline, diag, t

    def test_quarter_is_late(self):
        self.check_position(1, 82)

    def test_half_is_early(self):
        self.check_position(2, -105)

    def test_three_quarters_is_late(self):
        self.check_position(11, 153)

    def test_main_hit_is_early(self):
        self.check_position(0, -133)

    def test_no_rise_or_missing_head(self):
        for opt in ({'erase_head': True}, {'flat': True}):
            rows, _, x = self.example(**opt)
            self.assertEqual(refine_bar_repeats(x, x, rows, self.rate), rows)

    def test_target_must_be_measured_and_editable(self):
        for change in (dict(event=None), dict(clipped={'offset': 0}), dict(reason='sweep'),
                       dict(event=dict(offset=0, repeat_phase={'shift': 140}))):
            rows, t, x = self.example()
            rows[t].update(change)
            self.assertEqual(refine_bar_repeats(x, x, rows, self.rate), rows)

    def test_silence_in_either_view_blocks_change(self):
        rows, _, x = self.example()
        for source, drums in ((x, 0*x), (0*x, x)):
            self.assertEqual(refine_bar_repeats(source, drums, rows, self.rate), rows)

    def test_other_positions_do_not_vote(self):
        rows, _, x = self.example()
        for u in (11, 27):
            rows[u+4].update(frame=rows[u+4]['guide'], event=dict(offset=0), reason='multiband')
            start = rows[u]['guide']
            dest = rows[u+4]['guide']
            x[dest:dest+1000] = x[start:start+1000]
            rows[u]['event'] = None
        self.assertEqual(refine_bar_repeats(x, x, rows, self.rate), rows)

    def test_lag_disagreement(self):
        a = [dict(peer=k*16, lag=100, score=.91, margin=.3) for k in range(7)]
        self.assertIsNone(_joint(a, [dict(item, lag=130) for item in a], self.rate))
        self.assertIsNone(_joint(a, [dict(item, peer=item['peer']+4) for item in a], self.rate))

    def test_unchanged_output_and_reused_bar_are_rejected(self):
        before, after, diag, t = self.check_position(2, -127)
        with self.assertRaises(ValueError):
            verify_bar_repeats(before, before, diag, self.rate)
        v = diag[t]['evidence']['bar_phase']['vote']
        v['validation'][0] = v['training'][0]
        with self.assertRaises(ValueError):
            verify_bar_repeats(before, after, diag, self.rate)

    def test_bounds_and_invalid_coordinates(self):
        for key, value in (('guide', 10), ('frame', 3), ('slot', -1)):
            rows, t, x = self.example()
            rows[t][key] = value
            with self.assertRaises(ValueError):
                refine_bar_repeats(x, x, rows, self.rate)
        rows, t, x = self.example()
        with self.assertRaises(ValueError):
            refine_bar_repeats(x, x, rows, self.rate, drum_start=1)
        x[0, 0] = np.nan
        with self.assertRaises(ValueError):
            refine_bar_repeats(x, x, rows, self.rate)


if __name__ == '__main__':
    unittest.main()
