import numpy as np
import pytest

from superdj.pulse_meter import metrical_clock


def labels(m):
    bpm = 163.5
    times = .24 + np.arange(m*96+1)*60/bpm
    ticks = np.round(times, 2)
    bars = np.delete(ticks[::m], [3, 24, 64])
    return times, np.delete(ticks, [m, m+1, 7*m, 7*m+1, 7*m+2]), bars, bpm


@pytest.mark.parametrize("m", [3, 4])
def test_interior_labels_checked_and_gaps_do_not_become_hits(m):
    times, ticks, bars, bpm = labels(m)
    result = metrical_clock(ticks, bars, bpm+.11, 48000, beats_per_bar=m)
    assert result["observed_bars"] == 96
    assert result["unlabelled_quarter_indices"] == [m, m+1, 7*m, 7*m+1, 7*m+2]
    assert max(abs(times-np.array(result["quarter_frames"])/48000)) < .001
    assert "events" not in result
    with pytest.raises(ValueError):
        metrical_clock(ticks, bars, bpm, 48000, beats_per_bar=7-m)


def test_no_smoothing_across_a_bar_phase_break_or_an_unlabelled_section():
    times, ticks, bars, bpm = labels(3)
    mask = (ticks < times[96]) | (ticks > times[144])
    with pytest.raises(ValueError):
        metrical_clock(ticks[mask], bars, bpm, 48000, beats_per_bar=3)
    bars[:49] += .15
    with pytest.raises(ValueError):
        metrical_clock(ticks, bars, bpm, 48000, beats_per_bar=3)
