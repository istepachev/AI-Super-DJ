import numpy as np
import pytest

from superdj.pulse_audit import scan_pulses, recover_pulses
from superdj.review_events import analyze_percussion


def attacks(rate, meter, step, seed):
    # Four bars with independent random deviations at *every* sixteenth.
    rng = np.random.default_rng(seed)
    grid = np.rint(np.arange(16*meter)*step*rate).astype(int)+rate//5
    x = np.zeros((int(grid[-1]+rate*.3), 2), np.float32)
    truth = []
    for k, guide in enumerate(grid):
        n = round(min(.056, step*.5)*rate)
        t = np.arange(n)/rate
        sig = [np.sin(2*np.pi*(140*t-720*t*t)+.24),
               np.sin(2*np.pi*800*t+.3), rng.normal(0,.6,n)][k%3]
        hit = guide+int(rng.integers(-.012*rate,.012*rate))
        truth.append(hit)
        x[hit:hit+n] = (.35*sig*np.exp(-t/.018))[:,None]*[.9,(-1)**k]
    return x, grid, truth


@pytest.mark.parametrize("rate", [16000, 44100, 48000, 96000])
@pytest.mark.parametrize("meter,step", [(3,.125),(4,.125),(4,.070)])
def test_sample_truth(rate, meter, step):
    x, q, truth = attacks(rate, meter, step, 52+rate)
    result = scan_pulses(x, q, rate, beats_per_bar=meter)
    assert [(r['bar'], r['beat'], r['cell']) for r in result] == [
        (bar, beat, cell) for bar in range(1,5)
        for beat in range(1,meter+1) for cell in range(4)]
    assert [r['frame'] for r in result] == truth
    assert all(abs(r['offset_us'] - (t-g)*1e6/rate) < 1e-6
               for r,t,g in zip(result,truth,q))
    integrated = analyze_percussion(x,x.copy(),q,rate,beats_per_bar=meter)
    assert [r.get('frame') for r in integrated] == truth


def bed(rate,meter,step,seed,noise=.0002):
    x,g,tr=attacks(rate,meter,step,seed)
    rng=np.random.default_rng(seed+1)
    t=np.arange(len(x))/rate
    y=(x+(.025*np.sin(2*np.pi*89*t)+.016*np.sin(2*np.pi*429*t))[:,None]*[1,.7]+rng.normal(0,noise,x.shape)).astype('float32')
    z=(x+.003*np.sin(2*np.pi*89*t)[:,None]+rng.normal(0,noise,x.shape)).astype('float32')
    return y,z,g,tr


@pytest.mark.parametrize("rate", [16000, 44100, 48000, 96000])
@pytest.mark.parametrize("meter,step", [(3,.125),(4,.125),(4,.070)])
def test_continuing_background_sample_truth(rate, meter, step):
    y, z, q, truth = bed(rate,meter,step,52+rate)
    out = analyze_percussion(y,z,q,rate,beats_per_bar=meter)
    assert [r.get('frame') for r in out] == truth
    assert all(row['event']['offset']+int(tick)==ref for row,tick,ref in zip(out,q,truth))


def test_causal_break_needs_both_clocks_and_preserves_prior():
    from superdj.pulse_edges import refine_observed_edges
    rate = 48000
    y, z, q, truth = bed(rate,3,.125,114)
    events = [dict(guide=int(t), frame=int(f-25), reason='multiband',
                   event=dict(offset=int(f-25-t))) for t,f in zip(q,truth)]
    for shift in (1, 19, 240, -160, 2000):
        assert refine_observed_edges(y,np.roll(z,shift,axis=0),events,rate)==events
    assert refine_observed_edges(y,np.zeros_like(z),events,rate)==events
    partial = refine_observed_edges(y,z[153:],events,rate,drum_start=153)
    assert [p['frame'] for p in partial]==truth
    assert all(p['event']['prior_frame']==old['frame'] and p['event']['prior']==old['event']
               for p,old in zip(partial,events))
    empty = [dict(guide=int(t),frame=None,event=None) for t in q]
    assert refine_observed_edges(y,z,empty,rate)==empty


@pytest.mark.parametrize('seed,meter,step,noise,i', [
    (110500, 3, .110, .001, 5), (110521, 4, .130, .001, 47),
    (110715, 4, .130, .003, 14), (110715, 4, .130, .003, 53),
    (110658, 4, .073, .003, 53)])
def test_weak_first_sample_in_a_noisy_stereo_burst(seed, meter, step, noise, i):
    from superdj.pulse_edges import _spatial_pickup, refine_observed_edges
    rate = 48000
    source, layer, q, truth = bed(rate, meter, step, seed, noise)
    t = np.arange(len(source))/rate
    source += (.012*np.cos(2*np.pi*738*t)[:, None]*[-.3, .9]).astype('float32')
    actual = int(truth[i])
    assert _spatial_pickup(source, layer[133:], actual+1, rate, 133)
    assert not _spatial_pickup(source, layer[134:], actual+1, rate, 133)
    assert not _spatial_pickup(source, -layer, actual+1, rate, 0)
    events = [dict(guide=int(q[i]), frame=actual+9, reason='multiband',
                   event=dict(offset=int(actual+9-q[i])))]
    result = refine_observed_edges(source, layer[133:], events, rate, drum_start=133)
    assert result[0]['frame'] == actual
    assert result[0]['event']['prior_frame'] == actual+9
    assert events[0]['frame'] == actual+9


def test_sustain_silence_and_displaced_layer():
    rate = 48000
    x, q, _ = attacks(rate, 3, .125, 44)
    t = np.arange(len(x))/rate
    silence = np.zeros_like(x)
    for val in [silence, np.sin(2*np.pi*t*67)[:,None]*np.ones((1,2))]:
        assert all(r['frame'] is None for r in scan_pulses(val,q,rate))
    blank = [dict(slot=i, guide=int(g), event=None) for i,g in enumerate(q)]
    for layer in [silence, np.roll(x, 575, axis=0)]:
        assert recover_pulses(x,layer,blank,rate) == blank
    assert all('frame' not in u for u in blank)


def test_midpoint_does_not_count_twice():
    rate = 48000
    x, q, _ = attacks(rate, 3, .07, 15)
    x[:] = 0
    start = (q[5]+q[6])//2
    x[start:start+500] = np.random.default_rng(7).normal(size=(500,2))
    rows = analyze_percussion(x,x,q,rate,beats_per_bar=3)
    assert not any(r.get('event') for r in rows)


def test_no_ghost_hits_or_custom_meter_on_invalid_input():
    x,q,_ = attacks(48000,3,.125,36)
    with pytest.raises(ValueError):
        analyze_percussion(x,x,q,48000,beats_per_bar=5)
    with pytest.raises(ValueError):
        analyze_percussion(x,x,q[::-1],48000)
    x[500] = np.nan
    with pytest.raises(ValueError):
        scan_pulses(x,q,48000)

def test_independent_bar_votes_and_unrelated_drum_track():
    from superdj.pulse_repeats import recover_stereo_repeats, _select

    rate = 16000
    ticks = 4000 + np.arange(80)*1700
    x = np.zeros((int(ticks[-1]+4000),2))
    rows = []
    burst = np.random.default_rng(1729).normal(0,.08,(200,2))
    for i,t in enumerate(ticks):
        row = dict(guide=int(t), slot=i, event=None, drum_peak_db=-20)
        if i%12 == 0:
            x[t+60:t+260] = burst
            if i!=12:
                row.update(event=dict(offset=60,method='multiband'),frame=int(t+60))
        rows.append(row)
    result = recover_stereo_repeats(x,x,rows,rate,beats_per_bar=3)
    assert result[12]['frame'] == ticks[12]+60
    assert {r['peer']//12 for r in result[12]['event']['proof']} >= {0,2}
    assert all(a == b for a,b in zip(rows,result) if a['slot']!=12)
    assert recover_stereo_repeats(x,np.roll(x,80,axis=0),rows,rate,beats_per_bar=3)==rows
    # Two distinct hits from a single bar are not two independent witnesses.
    assert _select([dict(peer=i,offset=9,correlation=.95) for i in [0,4]],12,12,rate) is None
    # Two conflicting clusters must never collapse into one by averaging.
    assert _select([dict(peer=i,offset=o,correlation=.95) for i,o in
                    [(0,2),(24,3),(36,46),(48,48)]],12,12,rate) is None
