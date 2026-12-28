"""The reference time is set before synthesis, never recovered from a beat grid."""
import numpy as np
import pytest
import soundfile as sf

from superdj.pulse_clock import subdivision_guides
from superdj.pulse_map import source_cells
from superdj.pulse_transfer import observe_deck, pair_forecast
from superdj.review_events import analyze_percussion
from superdj.review_stretch import render_landmarks, verify_landmarks


def _source(rate, meter, side):
    rng = np.random.default_rng(27012027+meter*31+side)
    intervals = np.linspace(.485, .521, meter*4)
    if side:
        intervals = intervals[::-1]
    q = np.rint((.4+np.r_[0., intervals.cumsum()])*rate).astype(int)
    grid = subdivision_guides(q)
    offsets = np.rint(.009*rate*rng.uniform(-1., 1., len(grid))).astype(int)
    truth = grid+offsets
    x = np.zeros((q[-1]+rate//3, 2), np.float32)
    y = np.zeros_like(x)
    s = np.arange(round(.045*rate))/rate
    for i, pos in enumerate(truth):
        hz = [106, 780, 3400, 5250][(i+side)%4]
        attack = np.sin(.31+2*np.pi*(hz*s-480*s*s))
        attack += rng.normal(0, .23, len(s))
        level = .14*np.exp(-135*s)
        pulse = (attack*level)[:, None]*[.91, (-1.)**(i//5)*.71]
        x[pos:pos+len(s)] = pulse
        y[pos:pos+len(s)] = pulse*[.81, .94]
    return x, y, q, grid, truth


@pytest.mark.parametrize("rate,meter", [(44100, 3), (48000, 4)])
def test_physical_onsets_across_four_bars_and_both_decoded_decks(tmp_path, rate, meter):
    beats = meter*4
    # Nonlinear phase, including inside each beat. Replacing the inner times
    # by interpolation of the quarters changes the expected result.
    clock = np.rint(rate*np.r_[0., np.linspace(.131, .121, beats*4).cumsum()]).astype(int)
    assert np.max(abs(subdivision_guides(clock[::4])-clock[:-1])) > 1
    reports = []
    for side, role in enumerate(("tail", "head")):
        x, y, q, guides, truth = _source(rate, meter, side)
        found = analyze_percussion(x, y, guides, rate, beats_per_bar=meter)
        assert [hit.get('frame') for hit in found] == list(truth)
        start = round(rate*.39)
        wanted = clock+start
        raw = tmp_path/(role+".wav")
        stem = tmp_path/(role+"-isolated.wav")
        output = tmp_path/(role+".flac")
        sf.write(raw, x, rate, subtype="FLOAT")
        sf.write(stem, y, rate, subtype="FLOAT")
        length = int(wanted[-1]+rate//3)
        warp = dict(trim_start_seconds=0., anchors=[
            dict(source_frame=0, output_frame=0),
            dict(source_frame=len(x), output_frame=length)],
            input_output_beat_mapping={role: [
                dict(source_seconds=u/rate, output_seconds=v/rate)
                for u, v in zip(q, wanted[::4])]})
        report = source_cells(raw, warp, {role: dict(path=str(stem))}, {role: beats}, rate,
                              beats_per_bar=meter, output_clocks={role: clock})
        section = report["roles"][role]
        assert section["supported_per_division"] == [beats]*4
        assert [v[1] for v in section["cells"]] == list(truth)
        assert section["target_frames"] == list(wanted[:-1])
        hits = [(v[1], t) for v, t in zip(section["cells"], section["target_frames"])]
        deck, _ = render_landmarks(x, [(0, 0), *hits, (len(x), length)], rate)
        assert verify_landmarks(x, deck, hits, rate) == list(wanted[:-1])
        sf.write(output, deck, rate, subtype="PCM_24")
        decoded, sample_rate = sf.read(output, dtype="float32", always_2d=True)
        assert sample_rate == rate and decoded.shape == deck.shape
        assert sf.info(output).subtype == "PCM_24"
        assert np.max(abs(deck-decoded)) <= 2.**-23
        measured = observe_deck(raw, output, report, rate)
        assert measured[role]["measured_per_division"] == [beats]*4
        assert all(row[2] == row[3] == 0 for row in measured[role]["measured"])
        reports.append(dict(source_subdivisions=report, rendered_subdivisions=measured))
    paired = pair_forecast(*reports, rate)
    assert paired["paired"] == beats*4 and paired["max_gap_us"] == 0
    assert all(q["paired"] == q["slots"] > 0 and q["max_gap_us"] == 0
               for q in paired["by_third"]+paired["by_division"])
