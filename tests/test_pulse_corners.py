"""An existing tone may have a sharper slope change at the end of its attack."""
import numpy as np
import pytest

from superdj import pulse_corners


def _scene(rate, duration=.00118):
    t = np.arange(int(rate*.24))/rate
    s = np.arange(int(rate*.06))/rate
    start = int(rate*.112)
    bed = .022*np.sin(2*np.pi*347*t[:, None]+[.4, .11])
    env = np.minimum((s+1/rate)/duration, 1.)*np.exp(-s/.023)
    phase = 2*np.pi*(109*s - 900*s*s)+.85
    hit = (env*np.sin(phase))[:, None]*[.28, -.17]
    x = bed.copy()
    x[start:start+len(hit)] += hit
    y = bed*.06
    y[start:start+len(hit)] += hit*[.93, .95]
    return start, x, y


@pytest.mark.parametrize("rate", [44100, 48000, 96000])
def test_time_is_first_corner_even_with_phase_error(rate):
    p, x, y = _scene(rate)
    orig = x.copy(), y.copy()
    for slip in (-.0005, .0005):
        hit = pulse_corners._locate(x, y, p+round(slip*rate), rate)
        assert hit and abs(hit[0]-p)*1.e6 <= 100*rate
        assert all(q["start"] < q["end"] for q in hit[1]["pairs"])
        for shift in (-.017, -.001, -.00035, .00035, .001, .017):
            wrong = np.roll(y, round(shift*rate), axis=0)
            assert pulse_corners._locate(x, wrong, p+round(slip*rate), rate) is None
    np.testing.assert_array_equal(x, orig[0])
    np.testing.assert_array_equal(y, orig[1])


def test_silence_boundary_one_edge_and_noise():
    p, x, y = _scene(48000, .00001)
    assert pulse_corners._locate(x, y, p, 48000) is None
    assert pulse_corners._locate(x, y, 13, 48000) is None
    for z in [np.zeros_like(x), np.random.default_rng(1165).normal(size=x.shape)]:
        assert pulse_corners._locate(z, z, p, 48000) is None


def test_new_timing_keeps_previous_receipt_and_respects_locks():
    p, x, y = _scene(48000)
    q = p+21
    offset = 3840
    primary = dict(slot=0, frame=q+offset, action="refinement", source_method="spectrum",
                   validation={"method": "waveform"}, timing_reference="original")
    r = dict(slot=0, frame=q+offset+20, event={"offset": 41})
    def refine(row, proof=primary):
        return pulse_corners.refine(x, y, [p], 48000, offset, [row], [proof])[0]
    newer = refine(r)
    assert abs(newer["frame"]-offset-p) <= 3
    assert newer["superseded"] == primary
    assert "superseded" not in primary
    for flag in ("locked", "manual", "close_pair", "clipped", "chirp_fit"):
        assert refine(dict(r, **{flag: True})) == primary
        assert refine(dict(r, event={flag: True})) == primary
    extra = dict(primary, action="additional")
    assert refine(r, extra) == extra
    assert refine(dict(r, bass_body={"corroborated": True})) == primary
