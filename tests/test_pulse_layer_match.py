import json

import numpy as np
import pytest
from scipy.signal import butter, sosfiltfilt

from superdj.pulse_layer_match import match_layer


def sounds(rate, bass=False):
    rng = np.random.default_rng(rate)
    x = rng.standard_normal((rate, 2))*.07
    if bass:
        x = sosfiltfilt(butter(3, (40, 350), fs=rate, btype="bandpass", output="sos"), x, axis=0)
    return x.astype("f4")


@pytest.mark.parametrize("rate", [16000, 44100, 48000, 96000])
@pytest.mark.parametrize("bass", [True, False])
def test_local_match_moves_with_layer(rate, bass):
    x = sounds(rate, bass)
    y = .4*x
    at = rate//2
    report = match_layer(x, y, [at, np.int64(at), 0, rate-1], rate, bass=bass)
    assert report["advisory_only"] and report["examined"] == 3
    assert set(report["matches"]) == {at}
    q = report["matches"][at]
    assert set(q["lags"]) == {0}
    assert q["relative_rms"] == pytest.approx(.4)
    assert q["local_correlation"] == pytest.approx(1.)
    for t in q["shifted"]:
        assert set(t["observed"]) == {t["shift"]}
        altered = np.roll(y, t["shift"], axis=0)
        assert not match_layer(x, altered, [at], rate, bass=bass)["matches"]
    assert json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("variant", ["mute", "bleed", "reverse", "centred_mute", "loop"])
def test_quiet_inverted_periodic_and_missing_centres(variant):
    x = sounds(48000)
    y = x.copy()
    if variant == "loop":
        x = y = np.tile(x[:200], (240, 1))
    else:
        if variant == "centred_mute":
            y[23925:24075] = 0
        else:
            y *= dict(mute=0, bleed=.01, reverse=-1)[variant]
    assert not match_layer(x, y, [24000], 48000)["matches"]


def test_reject_bad_inputs():
    x = sounds(48000)
    for y in (x[:-1], x[:, 0], np.full_like(x, np.nan), x.astype(int)):
        with pytest.raises(ValueError):
            match_layer(x, y, [20000], 48000)
    for invalid in (False, [True], [-1], [1.5], [48000]):
        with pytest.raises(ValueError):
            match_layer(x, x, invalid, 48000)
