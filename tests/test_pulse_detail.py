"""Independent, sample-indexed tests for the last onset refinement."""
from copy import deepcopy

import numpy as np
import pytest

from superdj.pulse_detail import refine_attacks
from superdj.review_events import _finish


def waveform(rate, *, noisy=False):
    rng = np.random.default_rng(27092026)
    ticks = np.rint((.18+.103*np.arange(12))*rate).astype(int)
    x = rng.normal(0, .00055, (ticks[-1]+int(.20*rate), 2))
    y = rng.normal(0, .00045, x.shape)
    t = np.arange(len(x))/rate
    bed = .022*np.cos(2*np.pi*292*t)+.018*np.sin(2*np.pi*69*t)
    x += bed[:, None]*[.53, 1.]
    y += bed[:, None]*.03
    cells, truth = [], []
    for j, tick in enumerate(ticks):
        pos = int(tick+rng.integers(-rate//40, rate//40))
        err = round(rate*(.00012 if j % 2 else -.00013))
        s = np.arange(round(.055*rate))/rate
        if noisy:
            tone = rng.normal(0, .54, len(s))
        else:
            frequency = [115., 380., 977., 2700.][j%4]
            tone = np.sin(2*np.pi*(frequency*s-421*s**2)+.64)
        width = .00063 if noisy else .0014
        shape = np.exp(-s/.013)*np.minimum(1., (s+1/rate)/width)
        hit = (.22*tone*shape)[:, None]*[.83, (-1.)**j]
        x[pos:pos+len(hit)] += hit
        y[pos:pos+len(hit)] += hit*[.92, .95]
        reason = 'multiband' if noisy else 'verified_ramp'
        cells.append(dict(slot=j, guide=int(tick), frame=pos+err, reason=reason,
                          event=dict(method=reason, offset=int(pos+err-tick))))
        truth.append(pos)
    return x.astype('float32'), y.astype('float32'), cells, np.asarray(truth)


@pytest.mark.parametrize('rate', [24000, 44100, 48000, 96000])
def test_damped_rises_are_localized_on_both_signals(rate):
    x, y, rows, truth = waveform(rate)
    saved = deepcopy(rows)
    out = refine_attacks(x, y[108:], rows, rate, drum_start=108)
    assert saved == rows
    assert refine_attacks(x, y[108:], out, rate, drum_start=108) == out
    selected = [i for i, row in enumerate(out) if row["event"].get("tone_fit")]
    assert len(selected) >= 9
    for i in selected:
        frame = out[i]['frame']
        assert frame == out[i]['guide'] + out[i]['event']['offset']
        assert abs(int(truth[i])-frame)*1.e6 <= 50*rate
        proof = out[i]["event"]["tone_fit"]
        assert abs(proof["layer"]["first"]-proof["source"]["first"])*1.e6 <= 50*rate
        assert proof['shift'] == frame-rows[i]['frame']


def test_noise_refinement_requires_a_shared_edge():
    rate = 48000
    x, y, rows, truth = waveform(rate, noisy=True)
    out = refine_attacks(x, y, rows, rate)
    indexes = [i for i, row in enumerate(out) if row["event"].get("noise_fit")]
    assert len(indexes) >= 8
    assert all(abs(out[i]["frame"]-truth[i]) <= 3 for i in indexes)
    assert refine_attacks(x, np.roll(y, 192, axis=0), rows, rate) == rows


def test_no_claim_without_evidence_and_locks_survive_all_passes():
    rate = 48000
    x, y, rows, _ = waveform(rate)
    assert refine_attacks(x, np.roll(y, 144, axis=0), rows, rate) == rows
    assert refine_attacks(np.zeros_like(x), y, rows, rate) == rows
    for i, row in enumerate(rows):
        row[("locked", "manual", "clipped")[i%3]] = True
        if i >= 6:
            row.update(frame=None, reason="unverified", event=None)
    frozen = deepcopy(rows)
    assert refine_attacks(x, y, rows, rate) == frozen
    assert _finish(x, y, rows, rate, drum_start=0, beats_per_bar=3) == frozen
    assert rows == frozen
    rows[0]["frame"] += 1
    with pytest.raises(ValueError):
        refine_attacks(x, y, rows, rate)


@pytest.mark.parametrize("rate", [44100, 48000, 96000])
def test_weak_leading_bass_is_checked_at_the_earlier_sample(rate):
    x, y, rows, t = waveform(rate)
    wait = round(.00027*rate)
    for i, cell in enumerate(rows):
        cell["frame"] = int(t[i]+wait)
        cell["event"]["offset"] = cell["frame"]-cell["guide"]
    before = deepcopy(rows)
    out = refine_attacks(x, y, rows, rate)
    assert rows == before
    seen = 0
    for i, row in enumerate(out):
        proof = row['event'].get('tone_fit', {})
        if "recheck" in proof:
            seen += 1
            assert abs(row["frame"]-t[i])*1.e6 <= 25*rate
            assert len(proof["support"]) >= 2
            assert abs(proof["recheck"]["shift"])*1.e6 <= 25*rate
    assert seen >= 1
    assert refine_attacks(x, np.roll(y, round(.002*rate), axis=0), rows, rate) == before
    assert refine_attacks(x, y, out, rate) == out
