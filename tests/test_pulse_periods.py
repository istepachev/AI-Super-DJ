"""Direct tests against signed, known delays, with no drum vocabulary."""
import json

import numpy as np
import pytest

from superdj.pulse_clock import subdivision_guides
from superdj.pulse_periods import rhythmic_intervals, _triangles


def recording(rate, meter, offsets, seed=118, width=.42):
    n = round(width*rate)
    rng = np.random.default_rng(seed)
    q = np.arange(len(offsets)*meter+1)*n+round(.2*rate)
    noise = rng.normal(0, .003, size=(int(q[-1])+round(.2*rate), 2))
    original = rng.normal(0, .05, size=(meter*n+round(.28*rate), 2))
    for bar, shift in enumerate(offsets):
        start = q[bar*meter]+shift-round(.14*rate)
        # Keep the neighbourhood of every slot from the intended bar.
        count = meter*n
        noise[start:start+count] += original[:count]
    return noise.astype('f4'), q


@pytest.mark.parametrize('rate,meter', [(16000, 3), (44100, 4), (48000, 3)])
def test_delayed_copies_include_a_closed_loop_and_a_real_grid_error(rate, meter):
    delays = [0, round(.017*rate), -round(.0005*rate)]
    x, q = recording(rate, meter, delays, width=.8)
    before = x.copy()
    result = rhythmic_intervals(x, rate, q, beats_per_bar=meter)
    assert result["advisory_only"]
    assert result["triangles"] and all(z["closed"] for z in result["triangles"])
    assert {i["slot"] % 4 for i in result["cells"] if i["closed"]} == {0, 1, 2, 3}
    assert all(c["status"] == "repeated" for c in result["cells"])
    for z in result["links"]:
        i, j = z["slots"]
        actual = delays[j//(4*meter)]-delays[i//(4*meter)]
        assert z["lag_samples"] == [actual]*3
        assert z["within_250us"] is (actual == 0)
    assert json.loads(json.dumps(result)) == result
    assert np.array_equal(before, x)


def test_support_on_one_side_only_or_a_single_spike_is_insufficient():
    sr = 16000
    x, q = recording(sr, 3, [0, 0, 0])
    y = np.zeros_like(x)
    for t in q[:-1]:
        y[t] = .5
    assert not rhythmic_intervals(y, sr, q, beats_per_bar=3)["links"]
    for t in q[:-1]:
        x[t-1400:t-4] = 0.
    z = rhythmic_intervals(x, sr, q, beats_per_bar=3)
    assert all(not c["links"] for c in z["cells"][::4])


def test_silence_tones_and_unrelated_random_audio_are_not_time_evidence():
    sr = 16000
    raw, q = recording(sr, 4, [0, 0, 0])
    tone = np.sin(np.arange(len(raw))*2*np.pi*4600/sr)
    for x in (np.zeros_like(raw), np.stack((tone, tone), axis=1),
              np.random.default_rng(128).normal(size=raw.shape)):
        z = rhythmic_intervals(x, sr, q, beats_per_bar=4)
        assert not z["links"] and not z["triangles"]
        assert {c["status"] for c in z["cells"]} == {"unresolved"}


def test_clock_closure_uses_all_lags_and_distinguishes_three_bars():
    def links(k, step=12):
        return [dict(slots=[0, step], lag_samples=[3, 5, 6]),
                dict(slots=[step, 2*step], lag_samples=[6, 9, 10]),
                dict(slots=[0, 2*step], lag_samples=[4, 9, k])]
    assert not list(_triangles(links(12, 4), 48000, 3))
    hit, = _triangles(links(21), 48000, 3)
    assert hit == dict(slots=[0, 12, 24], worst_samples=12, closed=True)
    miss, = _triangles(links(22), 48000, 3)
    assert not miss["closed"] and miss["worst_samples"] == 13
    miss, = _triangles(links(21), 44100, 3)
    assert not miss["closed"]


def test_bad_clocks_crop_edges_and_absolute_ties():
    x = np.zeros((64003, 2))
    q = [0, 8001, 16003, 24004, 33001, 64003]
    z = rhythmic_intervals(x, 16000, q, beats_per_bar=4, origin_frame=37)
    assert [c["guide"] for c in z["cells"]] == subdivision_guides(np.array(q)+37).tolist()
    assert len(z["cells"]) == 4*(len(q)-1)
    for clock in ([0], [-1, 8000], [1, 1], [3, 95], [1, 64005], [0, 7200., 18000.]):
        with pytest.raises(ValueError):
            rhythmic_intervals(x, 16000, clock, beats_per_bar=4)
    for invalid in (dict(rate=16000, beats_per_bar=2), dict(rate=1, beats_per_bar=3),
                    dict(rate=16000, beats_per_bar=4, origin_frame=True)):
        with pytest.raises(ValueError):
            rhythmic_intervals(x, quarter_frames=q, **invalid)
    x[32, 0] = np.nan
    with pytest.raises(ValueError):
        rhythmic_intervals(x, 16000, q, beats_per_bar=3)


def test_links_cross_batch_boundary_and_do_not_duplicate_offsets():
    # Delay changes are at two exact thresholds and occur on both sides
    # of the 24-quarter processing boundary.
    sr = 48000
    shifts = [0, 0, 12, 12, 13, 0, -13]
    x, q = recording(sr, 4, shifts, width=.8)
    z = rhythmic_intervals(x, sr, q, beats_per_bar=4)
    links = {tuple(p["slots"]): p for p in z["links"]}
    assert len(links) == len(z["links"])
    for a, b in ((0, 2), (0, 4), (5, 6), (2, 6)):
        p = links[16*a, 16*b]
        lag = shifts[b] - shifts[a]
        assert p["lag_samples"] == [lag]*3
        assert p["within_250us"] is (abs(lag) <= 12)
    assert all(c["closed"] and not c["conflicts"] for c in z["cells"])


def test_two_bars_cannot_prove_a_cycle_even_when_the_audio_matches():
    x, q = recording(16000, 4, [0, 0], width=.8)
    z = rhythmic_intervals(x, 16000, q, beats_per_bar=4)
    assert len(z["links"]) == 16 and not z["triangles"]
    assert {c["status"] for c in z["cells"]} == {"paired"}
    x[:, 1] = -x[:, 0]
    assert not rhythmic_intervals(x, 16000, q, beats_per_bar=4)["links"]


def test_a_phase_jump_after_the_centre_cannot_confirm_the_wrong_interval():
    sr = 16000
    x, q = recording(sr, 3, [0, 0, 0], width=.8)
    for t in q[3:6]:
        x[t+1:t+1701] = x[t+181:t+1881].copy()
    z = rhythmic_intervals(x, sr, q, beats_per_bar=3)
    assert all(c["links"] == 0 for c in z["cells"][12:24:4])
    assert not any(c["closed"] for c in z["cells"][::4])
    assert all(c["closed"] for c in z["cells"][2::4])


@pytest.mark.parametrize("rate,meter", [(16000, 3), (44100, 4), (48000, 4)])
def test_opposite_polarity_preserves_original_report_and_follows_real_delays(rate, meter):
    delays = [0, -round(.017*rate), round(.0005*rate)]
    x, q = recording(rate, meter, delays, width=.8)
    x[:, 1] = -x[:, 0]
    saved = x.copy()
    before = rhythmic_intervals(x, rate, q, beats_per_bar=meter)
    z = rhythmic_intervals(x, rate, q, beats_per_bar=meter, stereo_intervals=True)
    assert {k: z[k] for k in before} == before and not z["links"]
    assert np.array_equal(saved, x)
    assert z["agreement"]["difference_only"] == z["agreement"]["repeated_slots"]
    assert len(z["agreement"]["difference_only"]) == meter*12
    assert not z["agreement"]["conflicting_links"]
    for e in z["difference"]["links"]:
        i, j = [k//(4*meter) for k in e["slots"]]
        assert e["lag_samples"] == [delays[j]-delays[i]]*3
    json.dumps(z, allow_nan=False)


def test_separate_rhythms_in_sum_and_difference_dispute_the_interval():
    rate = 48000
    left, q = recording(rate, 4, [0, 0, 0], seed=27, width=.8)
    right, _ = recording(rate, 4, [0, 13, 0], seed=28, width=.8)
    a, b = left[:, 0], right[:, 0]
    both = np.column_stack((a+b, a-b))
    z = rhythmic_intervals(both, rate, q, beats_per_bar=4, stereo_intervals=True)
    assert all(t["closed"] for t in z["triangles"]+z["difference"]["triangles"])
    assert z["agreement"]["shared_links"] == 48
    assert len(z["agreement"]["conflicting_links"]) == 32
    assert not z["agreement"]["repeated_slots"]
    assert z["agreement"]["disputed_slots"] == list(range(48))


def test_agreement_does_not_stitch_or_ignore_a_flank():
    from superdj.pulse_periods import _channel_agreement

    def link(i, j, last=0):
        return dict(slots=[i, j], lag_samples=[0, 0, last])

    mid = dict(links=[link(0, 16), link(16, 32)], triangles=[])
    side = dict(links=[link(0, 32)], triangles=[])
    assert not _channel_agreement(mid, side, 48000)["repeated_slots"]
    mid["links"].append(link(0, 32, 12))
    mid["triangles"] = [dict(slots=[0, 16, 32], closed=True)]
    assert _channel_agreement(mid, side, 48000)["repeated_slots"] == [0, 16, 32]
    side["links"][0] = link(0, 32, -1)
    assert not _channel_agreement(mid, side, 48000)["repeated_slots"]
    side["links"][0] = link(0, 32)
    assert not _channel_agreement(mid, side, 44100)["repeated_slots"]


def test_silence_cannot_supply_a_stereo_timing_loop():
    x, q = recording(16000, 3, [0, 0, 0])
    x[:] = 0
    z = rhythmic_intervals(x, 16000, q, beats_per_bar=3, stereo_intervals=True)
    assert not z["links"] and not z["difference"]["links"]
    assert not z["agreement"]["repeated_slots"]
    with pytest.raises(ValueError):
        rhythmic_intervals(x, 16000, q, beats_per_bar=3, stereo_intervals="true")
