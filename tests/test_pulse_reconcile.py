import copy

import numpy as np
import pytest

from superdj.pulse_coherence import confirm, contrast
from superdj.pulse_projection import verify_tone
from superdj.pulse_reconcile import corroborated_edges, merge_observations, reconcile


def scene(rate=48000, high=False):
    """Known sample times, varying sixteenths, anti-phase bass and a missing hit."""
    rng = np.random.default_rng(90071)
    guides = np.rint(rate*np.array([.31, .431, .547, .663])).astype(int)
    starts = guides+np.rint(rate*np.array([.0084, -.015, .019, -.021])).astype(int)
    a = np.arange(rate)/rate
    bed = .048*np.sin(2*np.pi*133*a)+.038*np.sin(2*np.pi*284*a+.8)
    x = bed[:, None]*[1., .94]+rng.normal(0, .0011, (rate, 2))
    y = rng.normal(0, .00052, x.shape)
    rows = []
    for i, t in enumerate(starts):
        rows.append(dict(slot=i, guide=int(guides[i]), reason="unverified",
                         frame=None, event=None))
        if i == 2:
            continue
        time = np.arange(round(.054*rate))/rate
        angle = (5100*time if high else 61*time+1.26*(1-np.exp(-time/.014)))
        ramp = np.clip((time+1./rate)/.00078, 0., 1.)
        s = .095*np.sin(2*np.pi*angle+.66)*ramp*np.exp(-time/.014)
        hit = s[:, None]*[.9, (-1)**i*.66]
        x[t:t+len(s)] += hit
        y[t:t+len(s)] += hit*[.85, 1.04]
    return x.astype('float32'), y.astype('float32'), starts, rows


@pytest.mark.parametrize("rate", [16000, 44100, 48000, 96000])
def test_masked_kick_signed_delay_and_blank(rate):
    x, y, starts, _ = scene(rate)
    t = starts[1]
    result = verify_tone(x, y, t, rate)
    assert result and result["method"] == "spectral_projection"
    assert len({m["window_ms"] for m in result["matches"]}) == 2
    assert all(abs(m["lag"])*1.e6 <= rate*250 for m in result["matches"])
    assert not confirm(x, y, starts[2], rate)
    assert not confirm(x, np.zeros_like(y), t, rate)
    assert not confirm(np.zeros_like(x), y, t, rate)
    assert contrast(y, 4, rate) is None


@pytest.mark.parametrize("high", [False, True])
def test_submillisecond_shifts_and_carrier_aliases(high):
    x, y, starts, _ = scene(high=high)
    t = int(starts[1])
    assert confirm(x, y, t, 48000)
    for lag in (-816, -48, -24, 24, 48, 816):
        assert not confirm(np.roll(x, lag, axis=0), y, t, 48000)


def test_common_onset_and_second_instrument_with_trim():
    x, y, t, rows = scene()
    first = int(t[3])-1207
    rows[3].update(reason="multiband", frame=first,
                   event=dict(offset=first-rows[3]['guide'], method="multiband"))
    before = copy.deepcopy(rows)
    old_x, old_y = x.copy(), y.copy()
    for fast in (True, False):
        reports = corroborated_edges(x, y[5000:-5000], rows, 48000, drum_start=5000, full=not fast)
        updated = merge_observations(rows, reports, 48000)
        assert all(abs(updated[i]["frame"]-t[i]) <= 12 for i in (0, 1))
        assert updated[2] == rows[2]
        assert updated[3]["frame"] == first
        extra, = updated[3]["secondary_onsets"]
        assert extra["action"] == "additional" and abs(extra["frame"]-t[3]) <= 12
    assert rows == before
    assert np.array_equal(x, old_x) and np.array_equal(y, old_y)


def test_prior_evidence_cannot_be_replaced_on_protected_cells():
    x, y, t, rows = scene()
    rows[0]["clipped"] = True
    rows[1]["manual"] = True
    rows[2]["locked"] = True
    rows[3]["bass_body"] = dict(region=int(t[3]))
    assert reconcile(x, y, rows, 48000) == rows
    assert not corroborated_edges(x, y, rows, 48000)
    rows[1].pop("manual")
    prior = int(t[1])+34
    rows[1].update(frame=prior, reason="multiband", event=dict(
        method="multiband", offset=prior-rows[1]["guide"], raw_agreement=True,
        close_pair=True, matches=[{"lag": 0}]))
    assert reconcile(x, y, rows, 48000) == rows


def contaminated(rate):
    ticks = np.rint(rate*np.array([.31, .431, .547, .663])).astype(int)
    starts = ticks+np.rint(rate*np.array([.0084, -.015, .019, -.021])).astype(int)
    a = np.arange(rate)/rate
    rng = np.random.default_rng(8648)
    bed = .022*np.sin(2*np.pi*133*a)+.014*np.cos(2*np.pi*700*a)
    x = bed[:, None]*[1., .87]+rng.normal(0, .00031, (rate, 2))
    y = bed[:, None]*[.24, .12]+rng.normal(0, .00073, x.shape)
    rows = []
    for i, t in enumerate(starts):
        time = np.arange(round(.054*rate))/rate
        s = .27*np.sin(2*np.pi*(170+i*46)*time+.66)*np.exp(-time/.014)
        hit = s[:, None]*[.9, (-1)**i*.66]
        x[t:t+len(s)] += hit
        y[t:t+len(s)] += hit*[.85, 1.04]
        first = int(t+(-1)**i*round(.0009*rate))
        rows.append(dict(slot=i, guide=int(ticks[i]), frame=first,
                         reason="common_edge" if i%2 else "verified_ramp",
                         event=dict(offset=first-int(ticks[i]), stereo_correlation=.99,
                                    crossings=[first]*3, peers=[1, 2], matches=[{'lag': 0}])))
    return x.astype('float32'), y.astype('float32'), starts, rows


@pytest.mark.parametrize("rate", [44100, 48000])
def test_original_rise_preserves_the_untrimmed_clock(rate):
    x, y, starts, rows = contaminated(rate)
    before = copy.deepcopy(rows)
    def audit(layer):
        return corroborated_edges(x, layer[5000:-5000], rows, rate, drum_start=5000)
    reports = audit(y)
    assert [r["action"] for r in reports] == ["source_rise"]*4
    corrected = merge_observations(rows, reports, rate)
    for i, row in enumerate(corrected):
        assert row["frame"] == starts[i]
        proof = row["event"]["proof"]
        assert proof["validation"]["broadband_delay"]["lag"] == 0
        assert proof["prior_frame"] == rows[i]["frame"]
        assert proof["trials"] == [starts[i]]*3
    assert rows == before
    for lag in (-816, -24, 24, 816):
        assert not audit(np.roll(y, lag, axis=0))
    # Never promote a stale result after the user locked or moved an attack.
    rows[0]["event"]["locked"] = True
    rows[1]["manual"] = True
    rows[2]["clipped"] = True
    rows[3]["frame"] += 1
    assert merge_observations(rows, reports, rate) == rows
    with pytest.raises(ValueError, match="Inconsistent source evidence"):
        audit(y)
    rows[3]["event"]["offset"] += 1
    rows[3]["bass_body"] = dict(region=int(starts[3]))
    assert not audit(y)


def _sweep_record(rate, delta, gap):
    def samples(us):
        return round(us*rate/1.e6)
    old = rate//4
    first = old+samples(delta)
    raw = dict(method="sweep", offset=0,
               sweep=dict(offset=samples(delta+gap), spread=samples(90), rise_db=40.),
               latencies=[[1, .95, .4], [2, .97, .35]])
    row = dict(slot=0, frame=old, guide=old, event=raw, reason="sweep")
    observations = {k: dict(lag_samples=[0, 0, 0], min_correlation=.8, min_margin=.27)
                    for k in ("white", "slope")}
    check = dict(method="waveform", broadband_delay=dict(lag=0., matches=[{}, {}, {}]),
                 matches=observations)
    proof = dict(slot=0, frame=first, prior_frame=old, source_method="spectrum",
                 drum_method="waveform", timing_reference="original", validation=check,
                 trials=[first, first+1, first+1], action="additional")
    return row, proof


@pytest.mark.parametrize("rate", [44100, 48000, 96000])
def test_sweep_window_centres_do_not_split_one_attack(rate):
    from superdj.pulse_reconcile import _same_attack
    hits = []
    for gap, delta in [(970, 3260), (1130, 3220)]:
        row, event = _sweep_record(rate, delta, gap)
        # Rebase two crops of the same recording.
        first = 8*rate
        start = first-event["frame"]
        assert _same_attack(row, event, rate)
        proposed = dict(event, action="sweep")
        chosen = merge_observations([row], [proposed], rate)[0]
        hits.append(chosen["frame"]+start)
        assert not chosen.get("secondary_onsets")
        assert chosen["event"]["prior_frame"] == row["frame"]
    assert hits == [8*rate, 8*rate]


def test_sweep_extra_support_requires_proof_for_the_same_hit():
    from superdj.pulse_reconcile import _same_attack
    row, proof = _sweep_record(48000, 3200, 1250)
    assert _same_attack(row, proof, 48000)
    for change in (
        lambda r,p: r.update(locked=True),
        lambda r,p: r["event"].update(manual=True),
        lambda r,p: r["event"]["sweep"].update(rise_db=4.),
        lambda r,p: r["event"].update(latencies=[[1,.99,.33]]),
        lambda r,p: r["event"]["sweep"].update(offset=230),
        lambda r,p: p.update(drum_method="phase_onset"),
        lambda r,p: p.update(trials=[p["frame"]]),
        lambda r,p: p["validation"]["matches"].pop("slope"),
        lambda r,p: p["validation"]["matches"]["white"].update(lag_samples=[0,0,9]),
        lambda r,p: p["validation"]["broadband_delay"].update(lag=4),
        lambda r,p: p["validation"].pop("broadband_delay"),
    ):
        case, test = copy.deepcopy((row, proof))
        change(case, test)
        assert not _same_attack(case, test, 48000)
    late, p = _sweep_record(48000, 3200, -1250)
    assert not _same_attack(late, p, 48000)
