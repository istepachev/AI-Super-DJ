import numpy as np
import pytest

from superdj.pulse_clock import subdivision_guides, local_guides
from superdj.pulse_consensus import analysis_windows, context_consensus


@pytest.mark.parametrize('meter', [3,4])
@pytest.mark.parametrize('role', ['head','tail'])
def test_missing_beat_and_false_doublet(meter, role):
    n = meter*6
    truth = .75 + np.arange(n+1)*.507
    beats = np.sort(np.r_[np.delete(truth,[meter+1]),truth[meter+2]+.08])
    boundary = truth[0] if role == 'head' else truth[-1]
    r = local_guides(beats,truth[::meter],48000,boundary,role,beats_per_bar=meter,bars=6)
    assert r['quarter_frames'] == np.rint(truth*48000).tolist()
    assert r['inferred_indices'] == [meter+1]
    assert len(r['guide_frames']) == n*4


def test_guide_round_once_and_no_rounded_intervals():
    rng = np.random.default_rng(54)
    quarters = np.cumsum(rng.integers(13100,31100,107))
    expected = np.rint(np.interp(np.arange(106*4)*.25,
                                 np.arange(107),quarters))
    frames = subdivision_guides(quarters)
    assert np.array_equal(frames, expected)
    assert np.array_equal(frames[::4],quarters[:-1])
    for positions in [[1,2], [2,1], [1.,5.], [1,5,5], [], [-1,5]]:
        with pytest.raises(ValueError):
            subdivision_guides(positions)


def test_no_guess_without_bar_evidence():
    for n in [2,3,4]:
        with pytest.raises(ValueError):
            local_guides([0,1,2,3], [0,1,3], 48000, 0, 'head', beats_per_bar=n)
    with pytest.raises(ValueError):
        local_guides(np.arange(20)*.5, np.arange(6)*2, 48000, 30, 'tail', beats_per_bar=4)


@pytest.mark.parametrize('origin', [0, 1, 301, 1024, 22443])
def test_half_samples_keep_the_same_source_frame_across_crops(origin):
    q = np.cumsum([37001, 21011, 21009, 21010, 21012, 20485])
    assert np.array_equal(subdivision_guides(q-origin, origin_frame=origin)+origin,
                          subdivision_guides(q))
    for invalid in (-1, True, 0.5):
        with pytest.raises(ValueError):
            subdivision_guides(q, origin_frame=invalid)


def passes(offsets):
    out=[]
    for n, value in enumerate(offsets):
        start = 5000*n
        rows = [dict(slot=i,guide=40000+6000*i-start,event=None) for i in range(48)]
        if value is not None:
            rows[5].update(event=dict(offset=value), frame=rows[5]['guide']+value)
        out.append(dict(start=start,stop=400000,rows=rows))
    return out


def test_multiple_contexts_keep_an_observed_frame():
    tests = passes([30,32,50,-55,None])
    results = context_consensus(tests,48000,beats_per_bar=3)
    assert results == context_consensus(tests[::-1],48000,beats_per_bar=3)
    assert results[5]['frame'] == 70032
    assert results[5]['votes']==3 and results[5]['observed']==4
    assert results[5]['span_samples']==20
    assert results[12]['beat']==1 and results[12]['bar']==2
    assert all(r['frame'] is None for r in results if r['slot']!=5)


def test_context_may_not_convert_competing_attacks_to_mean_or_grid():
    for sequence in [[-35,-35,0,35,35],[-400,180,-400,180,None],[None,0,None]]:
        assert context_consensus(passes(sequence),48000)[5]['frame'] is None
    assert context_consensus(passes([9,9,10]),48000,max_span_us=0)[5]['frame']==70009
    assert context_consensus(passes([8,9,10]),48000,max_span_us=0)[5]['frame'] is None


def test_reject_bad_context_coordinates_and_votes():
    data = passes([2,1,3])
    with pytest.raises(ValueError):
        context_consensus([data[0]]*3,48000)
    data[2]['rows'][4]['guide']+=5
    with pytest.raises(ValueError):
        context_consensus(data,48000)
    data = passes([2,1,3])
    data[0]['rows'][5]['frame']+=1
    with pytest.raises(ValueError):
        context_consensus(data,48000)
    with pytest.raises(ValueError):
        context_consensus(passes([3050,3050,3050]),48000)


def test_windows_are_real_source_data_only():
    for shift in [26000, 48000, 128000, 240000, 450000]:
        q = np.arange(64)*6000+shift
        n = int(q[-1])+1200
        spans = list(analysis_windows(q,48000,n))
        assert len({x for x,y in spans}) == 5
        assert all(0 <= x < q[0] and q[-1] < y <= n for x,y in spans)
    with pytest.raises(ValueError):
        list(analysis_windows(np.arange(16)*6000,48000,150000))


@pytest.mark.parametrize('rate',[44100,48000,96000])
def test_short_recording_intro_preserves_real_neighbourhoods(rate):
    q = np.arange(64)*round(rate*.125)+round(rate*.18)
    n = int(q[-1])+rate
    windows = list(analysis_windows(q,rate,n))
    assert len(windows)==5
    assert all(0<=i<=q[0]-rate*.1 and q[-1]<j<=n for i,j in windows)
    assert min(np.diff([i for i,j in windows]))>=rate*.017
    with pytest.raises(ValueError,match='pre-roll'):
        list(analysis_windows(q-round(rate*.07),rate,n))
