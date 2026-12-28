"""An overlapping crop may find a second instrument before the first one."""

import copy
from itertools import product
import json
import random

import pytest

from superdj.pulse_consistency import common_observation, compare_windows
from tools.review_source_pulses import review_request


def _window(first, offsets=(10,), meter=4):
    q = [48000+24000*(first+i) for i in range(meter+1)]
    passes = []
    for pad in (0, 100, 220, 340, 465):
        start = q[0]-40000-pad
        rows = []
        for i in range(4*meter):
            g = q[0]+6000*i-start
            t = g+offsets[0]
            other = [dict(slot=i, prior_frame=t, frame=g+v, action="additional",
                          source_method="impulse", validation={"method": "waveform"})
                     for v in offsets[1:]]
            rows.append(dict(slot=i, guide=g, frame=t, event=dict(offset=offsets[0]),
                             secondary_onsets=other))
        passes.append(dict(start=start, stop=q[-1]+48000, rows=rows))
    cells = []
    for row in passes[0]["rows"]:
        data = {k: [z["frame"] for z in row["secondary_onsets"]]
                for k in ("earlier", "later", "original")}
        t = row["frame"]
        cells.append(dict(slot=row["slot"], original=t, earlier=t, later=t,
                          status="stable", additional=data))
    probe = dict(rate=48000, shift_samples=[-498, 498], status="measured", cells=cells)
    return dict(schema="native-pulse-review-v1", source_sha256="a"*64, rate=48000,
                beats_per_bar=meter, quarter_frames=q, contexts=passes, phase_probe=probe)


@pytest.mark.parametrize("meter", [3, 4])
def test_same_observation_found_in_other_role_all_subdivisions(meter):
    left = _window(0, (10,), meter)
    right = _window(1, (290, 10), meter)
    reviews = [left, right]
    before = copy.deepcopy(reviews)
    report = review_request({"compare_windows": reviews})
    assert report["advisory_only"] and reviews == before
    assert report["metrics"]["overlapping"] == (meter-1)*4
    for i, row in enumerate(report["cells"]):
        assert row["window_slots"] == [[0, 4+i], [1, i]]
        assert row["subdivision"] == i % 4
        assert row["primary"]["status"] == "disagreement"
        assert row["including_other"]["frames"] == [row["guide"]+10]*2
    json.dumps(report, allow_nan=False)


def test_manual_clock_and_two_families_do_not_allow_automatic_selection():
    a, b = _window(0, (12, 400)), _window(1, (400, 12))
    a["contexts"][1]["rows"][4]["event"]["manual"] = True
    obs = compare_windows([a, b])["cells"]
    assert obs[0]["including_other"] == {"status": "protected"}
    assert all(c["including_other"] == {"status": "ambiguous"} for c in obs[1:])


def test_missing_context_or_missing_alternate_does_not_count():
    left, right = _window(0), _window(1, (300, 10))
    right["phase_probe"]["cells"][0]["additional"]["earlier"] = []
    for p in left["contexts"][:2]:
        p["rows"][5].update(frame=None, event=None)
    left["phase_probe"]["cells"][5]["original"] = None
    left["phase_probe"]["cells"][5]["status"] = "probe_only"
    obs = compare_windows([left, right])["cells"]
    assert obs[0]["including_other"] == {"status": "disagreement"}
    assert obs[1]["including_other"] == {"status": "incomplete"}
    assert compare_windows([_window(1), _window(7)])["status"] == "no_common_guides"


def test_reject_duplicate_mixed_or_relabelled_inputs():
    a = _window(0)
    for b in (a, dict(_window(1), rate=44100), dict(_window(1), source_sha256="b"*64),
              _window(1, meter=3), dict(_window(1), contexts=[]),
              dict(_window(1), quarter_frames=_window(2)["quarter_frames"])):
        with pytest.raises(ValueError):
            compare_windows([a, b])
    with pytest.raises(ValueError):
        review_request({"compare_windows": [a, _window(1)], "source": "not used"})


def test_endpoints_across_windows_cannot_accumulate_error_or_gain_a_vote():
    one = (4000, 4000, 4000)
    two = (4012, 4012, 4012)
    last = (4024, 4024, 4024)
    assert common_observation([[one], [two]], 48000)["status"] == "unique"
    assert common_observation([[one], [two]], 44100)["status"] == "disagreement"
    assert common_observation([[one], [two], [last]], 48000)["status"] == "disagreement"
    assert common_observation([[one, one], []], 48000)["status"] == "incomplete"
    assert common_observation([[one], [(4010, 4009, 4013)]], 48000)["status"] == "disagreement"
    for invalid in [(0, 1, 2), (1, -1, 1), (2, 1, 14), (3.4, 3, 4), (True, 1, 1)]:
        with pytest.raises(ValueError):
            common_observation([[one], [invalid]], 48000)


def test_against_all_combinations_of_recorded_intervals():
    rng = random.Random(5094)
    for _ in range(350):
        cases = []
        for _ in range(rng.randrange(2, 6)):
            slots = []
            for _ in range(rng.randrange(1, 5)):
                n = rng.randrange(100, 130)
                slots.append((n, n-rng.randrange(3), n+rng.randrange(3)))
            cases.append(slots)
        fits = {c for c in product(*cases)
                if max(t[2] for t in c)-min(t[1] for t in c) <= 12}
        measured = common_observation(cases, 48000)
        if len(fits) == 1:
            assert measured["frames"] == [p[0] for p in next(iter(fits))]
        else:
            assert measured["status"] == ("ambiguous" if fits else "disagreement")

def test_recheck_does_not_change_decisions_or_touch_protected_guides():
    left, right = _window(0), _window(1, (100,))
    left["contexts"][0]["rows"][4]["manual"] = True
    inputs = [left, right]
    before = copy.deepcopy(inputs)
    seen = []

    def measure(guide):
        seen.append(guide)
        t = guide+10
        return dict(status="stable", frame=t, corroborating_frames=[t, t])

    report = compare_windows(inputs, recheck=measure)
    assert inputs == before
    assert report["metrics"]["reference_inspect"] == 11
    assert report["metrics"]["primary_disagreement"] == 12
    first, *rest = report["cells"]
    assert first["including_other"]["status"] == "protected"
    assert "inspection_reference" not in first
    assert seen == [c["guide"] for c in rest]
    for c in rest:
        assert c["inspection_reference"]["frame"] == c["guide"]+10
        assert c["including_other"]["status"] == "disagreement"


def test_cli_rechecks_file_and_each_decoded_context(monkeypatch):
    import io
    import hashlib
    import numpy as np
    import soundfile as sf
    from tools.review_source_pulses import _digest

    data = np.zeros((240000, 2), dtype="f4")
    data[72010] = .6
    memory = io.BytesIO()
    sf.write(memory, data, 48000, format="WAV", subtype="FLOAT")
    binary = memory.getvalue()
    sha = hashlib.sha256(binary).hexdigest()
    sf_open = sf.SoundFile
    monkeypatch.setattr(sf, "SoundFile", lambda path: sf_open(io.BytesIO(binary)))
    monkeypatch.setattr("superdj.history.content_hash", lambda path: sha)
    inputs = [_window(0), _window(1, (80,))]
    spec = dict(compare_windows=inputs, recheck_source="source.wav")
    with pytest.raises(ValueError, match="original stereo file"):
        review_request(spec)
    for record in inputs:
        record["source_sha256"] = sha
        for c in record["contexts"]:
            c["source_pcm_sha256"] = _digest(data[c["start"]:c["stop"]])
    result = review_request(spec)
    assert result["metrics"]["reference_inspect"] == 1
    assert result["cells"][0]["inspection_reference"]["frame"] == 72010
    assert result["metrics"]["reference_unconfirmed"] == 11
    inputs[1]["contexts"][-1]["source_pcm_sha256"] = "0"*64
    with pytest.raises(ValueError, match="different stereo excerpt"):
        review_request(spec)
