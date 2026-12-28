"""Recheck both instruments on two shifted grids without duplicating votes."""
import copy
import json

import pytest

from superdj.pulse_candidates import inspect_candidates


def trial():
    passes = []
    for j in range(5):
        lo = j*350
        rows = []
        for i in range(12):
            g = 48000+6000*i-lo
            event = dict(frame=g+220+j, slot=i, action="additional", source_method="impulse",
                         validation={"method": "waveform"})
            rows.append(dict(slot=i, guide=g, frame=g+j, event=dict(offset=j),
                             secondary_onsets=[event]))
        passes.append(dict(start=lo,stop=180000,rows=rows))
    cells = []
    for row in passes[0]["rows"]:
        extra = {key: [row["guide"]+220] for key in ("earlier", "original", "later")}
        cells.append(dict(slot=row["slot"], original=row["frame"], earlier=row["frame"],
                          later=row["frame"], status="stable", additional=extra))
    probe = dict(rate=48000,shift_samples=[-498,498],status="measured",cells=cells)
    return passes, probe


def test_two_hits_on_each_of_three_quarters_and_every_subdivision():
    data = trial()
    before = copy.deepcopy(data)
    result = inspect_candidates(*data, 48000, beats_per_bar=3)
    assert result["slots"] == result["events"] == 12
    json.dumps(result,allow_nan=False)
    assert all(len(p["context_starts"]) == 5 and p["span_samples"] == 4
               and p["frame"]-p["primary"] == 220 for p in result["cells"])
    assert data == before
    for p in data[0][:2]:
        p["rows"][3]["secondary_onsets"] = []
    data[1]["cells"][3]["additional"]["original"] = []
    assert inspect_candidates(*data,48000)["events"] == 11


def test_original_may_change_order_but_every_clock_must_support_the_event():
    passes,p = trial()
    row = passes[1]["rows"][0]
    row["frame"] += 220
    row["event"]["offset"] += 220
    row["secondary_onsets"][0]["frame"] -= 220
    cell = p["cells"][0]
    cell["earlier"],cell["additional"]["earlier"][0] = 48223,48000
    cell["status"] = "disagreement"
    res = inspect_candidates(passes,p,48000)
    assert res["slots"] == 12
    assert [z["frame"] for z in res["cells"] if z["slot"] == 0] == [48002,48222]
    p["cells"][3]["additional"]["later"] = []
    p["cells"][4]["additional"]["earlier"][0] += 13
    p["cells"][5]["additional"]["later"][0] -= 9
    res = inspect_candidates(passes,p,48000)
    assert not {3,4,5}.intersection(z["slot"] for z in res["cells"])


def test_same_pass_duplicates_edge_cases_and_old_phase_receipts():
    passes,p = trial()
    row = passes[3]["rows"][2]
    row["secondary_onsets"].append(dict(row["secondary_onsets"][0],frame=row["guide"]+221))
    row = passes[4]["rows"][3]
    row["secondary_onsets"][0].update(validation=None,waveforms={"raw":True},broadband_delay={"lag":0})
    for j in (2,3):
        passes[j]["rows"][4]["clipped"] = True
    for window in passes:
        row = window["rows"][5]
        row["secondary_onsets"][0]["frame"] = row["guide"]+2600
    p["cells"][5]["additional"] = dict.fromkeys(("earlier","later","original"),[80600])
    assert inspect_candidates(passes,p,48000)["slots"] == 9
    with pytest.raises(ValueError):
        inspect_candidates(passes[:4]+[passes[0]],p,48000)
    p["cells"][0]["additional"]["original"] = []
    with pytest.raises(ValueError):
        inspect_candidates(passes,p,48000)
    p["cells"][0].pop("additional")
    assert inspect_candidates(passes,p,48000)["status"] == "missing_shifted_alternatives"


def test_invalid_or_unsubstantiated_extra():
    passes,p = trial()
    passes[4]["rows"][3]["secondary_onsets"][0]["validation"] = None
    with pytest.raises(ValueError):
        inspect_candidates(passes,p,48000)


def listen_case():
    passes, probe = trial()
    for p in passes:
        for row in p["rows"]:
            t = row["secondary_onsets"][0]
            t.update(prior_frame=row["frame"], drum_method="waveform",
                     trials=[t["frame"]-2, t["frame"], t["frame"]+2])
    return passes,probe


def test_listen_order_does_not_move_primary_or_read_guide():
    from superdj.pulse_candidates import listen_first
    row = listen_case()[0][0]["rows"][0]
    copy1 = copy.deepcopy(row)
    alt = row["secondary_onsets"][0]
    assert listen_first(row, 48000) == alt["frame"]
    assert row == copy1
    row["guide"] -= 298
    assert listen_first(row, 48000) == alt["frame"]
    row["event"]["proof"] = [{"peer": 3}]
    assert listen_first(row, 48000) == alt["frame"]
    row["event"]["method"] = "joint_stereo"
    assert listen_first(row, 48000) == row["frame"]


@pytest.mark.parametrize("flag", ("locked", "manual", "close_pair", "clipped"))
def test_listen_order_protects_edits_and_cropped_edges(flag):
    from superdj.pulse_candidates import listen_first
    row = listen_case()[0][0]["rows"][0]
    row["event"][flag] = True
    assert listen_first(row, 48000) == (None if flag == "clipped" else row["frame"])


def test_listen_order_requires_full_waveform_span_and_independent_evidence():
    from superdj.pulse_candidates import listen_first
    row = listen_case()[0][0]["rows"][0]
    alt = row["secondary_onsets"][0]
    f = alt["frame"]
    alt["trials"] = [f-7, f+6]
    assert listen_first(row, 48000) == row["frame"]
    alt["trials"] = [f-6, f+6]
    assert listen_first(row, 48000) == f
    assert listen_first(row, 44100) == row["frame"]
    for field in ("prior_frame","trials","source_method","drum_method","validation"):
        tmp = alt.pop(field)
        assert listen_first(row, 48000) == row["frame"]
        alt[field] = tmp


def test_two_strong_candidates_without_primary_do_not_guess_by_distance_to_tick():
    from superdj.pulse_candidates import listen_first
    row = listen_case()[0][0]["rows"][0]
    p = row["secondary_onsets"][0]
    f = row["frame"]-214
    other = dict(p, frame=f, trials=[f-2, f])
    row["secondary_onsets"].append(other)
    assert listen_first(row, 48000) == row["frame"]
    other.update(frame=f-53, trials=[f-53, f-54])
    assert listen_first(row, 48000) == p["frame"]
    row.update(frame=None, event=None)
    p["prior_frame"] = other["prior_frame"] = None
    assert listen_first(row, 48000) is None
    del row["secondary_onsets"][1]
    assert listen_first(row, 48000) == p["frame"]


def test_strict_listen_cues_need_the_first_crop_and_four_distinct_votes():
    from superdj.pulse_candidates import inspection_cues
    from superdj.pulse_precision import precision_report
    passes, probe = listen_case()
    prec = precision_report(passes,probe,48000,beats_per_bar=3)
    extra = inspect_candidates(passes,probe,48000,beats_per_bar=3)
    original = copy.deepcopy((passes,prec,extra))
    def cues():
        return inspection_cues(passes,prec,extra)["cells"]
    assert len(cues()) == 12 and all(k["changed"] for k in cues())
    assert (passes,prec,extra) == original
    passes[-1]["rows"][0]["secondary_onsets"][0]["trials"] = []
    assert cues()[0]["changed"]
    passes[-2]["rows"][0]["secondary_onsets"][0]["trials"] = []
    assert not cues()[0]["changed"]
    passes[0]["rows"][1]["secondary_onsets"][0]["trials"] = []
    assert not cues()[1]["changed"]
    passes[1]["rows"][2]["event"]["locked"] = True
    assert not cues()[2]["changed"]
    assert inspection_cues(passes,prec,dict(status="missing"))["cells"] == []
    passes[2]["start"] = passes[3]["start"]
    with pytest.raises(ValueError):
        cues()
