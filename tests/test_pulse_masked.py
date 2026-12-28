"""Sample references for stereo percussion superposed on an unrelated bed."""
import numpy as np
import pytest

from superdj.pulse_masked import recover_masked


def scene(rate=48000):
    rng = np.random.default_rng(4199503)
    t = np.arange(2*rate)/rate
    mix = rng.normal(0., .008, (len(t), 2))
    mix += np.sin(2*np.pi*(71*t+6*t*t))[:, None]*[.035, -.017]
    layer = rng.normal(0., .0006, mix.shape)
    grid = np.rint(rate*(.27+.118*np.arange(12))).astype(int)
    offsets = [0., -.028, .018, .006, None, -.008, .022, -.016, .004, None, .009, .014]
    refs = []
    for i, (tick, offset) in enumerate(zip(grid, offsets)):
        if offset is None:
            refs.append(None)
            continue
        at = int(tick+round(offset*rate))
        refs.append(at)
        s = t[:round(.06*rate)]
        if i % 3 == 0:
            pulse = np.sin(2*np.pi*(120*s-580*s*s)+.43)
        elif i % 3 == 1:
            pulse = np.sin(2*np.pi*842*s+.31)
        else:
            pulse = np.diff(rng.normal(0., .34, len(s)+1))
        envelope = np.exp(-s/.016)*np.minimum(1., (s+1/rate)/.00065)
        envelope *= np.minimum(1., (.06-s)/.004)
        hit = .26*(pulse*envelope)[:, None]*[.83, (-1.)**i]
        mix[at:at+len(s)] += hit
        layer[at:at+len(s)] += hit*[.95, .78]
    blank = [dict(slot=i, guide=int(n), reason='no_verified_rise', event=None)
             for i, n in enumerate(grid)]
    return mix.astype('float32'), layer.astype('float32'), blank, refs


@pytest.mark.parametrize('rate', [44100, 48000, 96000])
def test_noisy_mix_retains_subdivisions_and_rests(rate):
    x, y, cells, refs = scene(rate)
    got = recover_masked(x, y[121:], cells, rate, drum_start=121)
    for expected, row in zip(refs, got):
        if expected is None:
            assert not row.get('event') and row.get('frame') is None
            continue
        assert row.get('frame') is not None, (row['slot'], rate)
        assert abs(row['frame']-expected)*1.e6 <= 250*rate
        assert row['event']['offset'] == row['frame']-row['guide']
        proof = row['event']['support']
        assert len(proof) == 2
        for view in proof.values():
            shifts = view['lag_samples']
            assert len(shifts) == 3
            assert max(map(abs, shifts))*1.e6 <= 250*rate
            assert (max(shifts)-min(shifts))*1.e6 <= 100*rate
    assert all(not row['event'] for row in cells)


def test_wrong_time_background_and_one_sided_evidence():
    x, y, cells, _ = scene()
    for frames in (-144, 48, 816):
        assert recover_masked(x, np.roll(y, frames, axis=0), cells, 48000) == cells
    rng = np.random.default_rng(1040177)
    unrelated = rng.normal(0, .012, x.shape).astype('float32')
    assert recover_masked(unrelated, y, cells, 48000) == cells
    assert recover_masked(np.zeros_like(x), y, cells, 48000) == cells
    assert recover_masked(x, np.zeros_like(y), cells, 48000) == cells
    # A continuous bass note has no new attack at every grid division.
    t = np.arange(len(y))/48000
    tone = (.16*np.sin(2*np.pi*105*t))[:, None]*[1., -.8]
    assert recover_masked(x+tone, tone, cells, 48000) == cells


def test_previous_marks_are_preserved_and_checks_are_repeatable():
    x, y, cells, refs = scene()
    for i, method in enumerate(('sweep', 'digital_start', 'user_anchor', 'joint_break')):
        start = refs[i]-90
        cells[i].update(reason=method, frame=start,
                        event=dict(method=method, offset=start-cells[i]['guide']))
    cells[5]['clipped'] = True
    cells[6]['locked'] = True
    cells[7]['manual'] = True
    result = recover_masked(x, y, cells, 48000)
    assert result[0]['reason'] == 'masked_waveform'
    assert result[0]['event']['prior_frame'] == refs[0]-90
    assert result[0]['event']['prior'] == cells[0]['event']
    assert result[1:8] == cells[1:8]
    assert recover_masked(x, y, result, 48000) == result
    with pytest.raises(ValueError):
        recover_masked(x, y, cells, 48000, drum_start=2)
    cells[2]['frame'] += 1
    with pytest.raises(ValueError):
        recover_masked(x, y, cells, 48000)
