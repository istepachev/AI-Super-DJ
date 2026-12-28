"""Known first changed PCM samples, including deliberately empty cells."""
import numpy as np
import pytest

from superdj.pulse_ramp import recover_gradual
from superdj.review_events import analyze_percussion


def phrases(rate=48000, meter=4, step=.125, seed=7633, rise=.0025):
    rng = np.random.default_rng(seed)
    count = 16*meter
    dt = step*np.linspace(.98, 1.02, count)
    grid = np.rint((.3+np.r_[0, np.cumsum(dt[:-1])])*rate).astype(int)
    n = grid[-1] + int(.32*rate)
    t = np.arange(n)/rate
    hits = np.zeros((n, 2))
    refs = []
    for i, guide in enumerate(grid):
        if i % 9 in (1, 7) or (i % 5 == 0 and i > 16):
            refs.append(None)
            continue
        radius = round(.36*rate*step)
        at = guide + int(rng.integers(-radius, radius))
        kind = (i*7+3) % 5
        refs.append(int(at))
        width = round(.070*rate)
        s = np.arange(width)/rate
        if kind == 0:
            signal = np.sin(2*np.pi*(145*s-675*s*s)+.08)
        elif kind == 1:
            signal = np.sin(2*np.pi*(80*s+450*s*s)+.31)
        elif kind == 2:
            signal = np.sin(2*np.pi*870*s+.18)
        elif kind == 3:
            signal = rng.normal(0, .45, width)
        else:
            signal = np.sin(2*np.pi*3350*s+.35)
        volume = .28*(.45 if i % 4 == 3 else 1)
        signal *= volume*np.exp(-s/.017)*np.clip((s+1/rate)/max(1./rate, rise), 0, 1)
        signal *= np.clip((.07-s)/.005, 0, 1)
        hits[at:at+width] += signal[:, None]*[.85, (-1)**(i//9)]
    bed = (.025*np.sin(2*np.pi*91*t) + .019*np.sin(2*np.pi*362*t)
           + .008*np.sin(2*np.pi*1114*t))[:, None]
    source = (hits + bed*[1, .55] + rng.normal(0, .0009, hits.shape)).astype('float32')
    layer = (hits*[.91, .82] + bed*.065 + rng.normal(0, .00065, hits.shape)).astype('float32')
    return source, layer, grid, refs


@pytest.mark.parametrize('rise', [0., .00055, .0025])
def test_slow_and_abrupt_attacks_with_rests(rise):
    source, layer, grid, targets = phrases(rise=rise)
    found = analyze_percussion(source, layer, grid, 48000)
    assert sum(t is not None for t in targets) == 43
    for slot, (t, row) in enumerate(zip(targets, found)):
        assert row['guide'] == grid[slot]
        if t is None:
            assert row.get('frame') is None and not row.get('event')
        else:
            assert row['event']['offset'] == row['frame'] - row['guide']
            if rise:
                assert abs(t-row['frame']) <= 12  # 250 microseconds at 48 kHz
            else:
                assert t == row['frame']


def test_two_signals_and_crop_are_required():
    x, y, g, _ = phrases()
    blank = [dict(slot=i, guide=int(t), reason='missing', event=None) for i, t in enumerate(g)]
    result = recover_gradual(x, y[187:], blank, 48000, drum_start=187)
    assert sum(bool(row.get('event')) for row in result) == 43
    for sec in [.001, -.003, .017]:
        assert recover_gradual(x, np.roll(y, round(48000*sec), axis=0), blank, 48000) == blank
    assert recover_gradual(x, np.zeros_like(y), blank, 48000) == blank
    clipped = [dict(row, clipped=True) for row in blank]
    assert recover_gradual(x, y, clipped, 48000) == clipped
    assert all('frame' not in row for row in blank)


@pytest.mark.parametrize("rate,meter,mode,fold,extra", [
    (44100, 3, 0, 0, 0), (44100, 4, 2, 1, 0), (48000, 3, 1, 0, 0),
    (48000, 4, 2, 1, 0), (48000, 3, 2, 1, 0),
    # Narrow attacks with overlapping tails and a shorter clean history.
    (44100, 3, 2, 1, 9857431), (44100, 4, 2, 0, 9857431),
    (44100, 4, 2, 1, 9857431), (48000, 4, 1, 0, 9857431),
    # New upper-band attack during a bass tail and weak first lobes.
    (44100, 3, 2, 1, 42117163), (48000, 4, 0, 1, 42117163),
    (48000, 4, 2, 0, 42117163), (48000, 4, 2, 1, 42117163)])
def test_foreground_with_previous_stroke_still_decaying(rate, meter, mode, fold, extra):
    seed = 203151+830+rate+154*meter+41*fold+mode*7297+extra
    x, y, grid, truth = phrases(rate, meter, .083, seed, (0, .00055, .0025)[mode])
    events = analyze_percussion(x, y[113:], grid, rate, drum_start=113,
                                beats_per_bar=meter)
    for t, row in zip(truth, events):
        if t is None:
            assert not row.get('event') and row.get('frame') is None
            continue
        assert row['event']['offset'] == row['frame'] - row['guide']
        assert abs(row['frame']-t)*1000000 <= 250*rate
        if 'prior_frame' in row['event']:
            assert row['event']['prior_frame'] == row['guide'] + row['event']['prior']['offset']
    if (rate, meter, mode) == (48000, 3, 1):
        assert events[4]['event']['close_pair']
        assert events[4]['frame'] == truth[4] < truth[5]


def test_foreground_does_not_authorize_a_displaced_or_missing_layer():
    from superdj.pulse_foreground import recover_foreground
    x, y, grid, _ = phrases(meter=3, step=.083, seed=88402)
    empty = [dict(slot=i, guide=int(k), event=None, reason='missing')
             for i, k in enumerate(grid)]
    for samples in (48, -144, 816):
        moved = np.roll(y, samples, axis=0)
        assert recover_foreground(x, moved, empty, 48000) == empty
    assert recover_foreground(x, np.zeros_like(y), empty, 48000) == empty
    clipped = [dict(row, clipped=True) for row in empty]
    assert recover_foreground(x, y, clipped, 48000) == clipped
    assert all('frame' not in row for row in empty)
    with pytest.raises(ValueError):
        recover_foreground(x, y, empty, 48000, drum_start=133)
