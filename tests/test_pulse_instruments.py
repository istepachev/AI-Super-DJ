import numpy as np
import pytest

from superdj.pulse_instruments import instrumental_rises


@pytest.mark.parametrize('instrument,frequency',[('bass',73),('other',735),('other',3380)])
@pytest.mark.parametrize('rate',[44100,48000])
def test_held_notes_rests_and_independent_transient_clock(instrument,frequency,rate):
    ticks = np.rint((.4+np.arange(24)*.15)*rate).astype(int)
    n = int(ticks[-1]+rate*.4)
    impulse = np.zeros((n,2),dtype='float32')
    time = np.arange(round(.4*rate))/rate
    targets = {}
    for i in (0,4,8,16,20):
        pos = int(ticks[i]+(19-i)*.0007*rate)
        targets[i] = pos
        tone = np.sin(2*np.pi*frequency*time+.32)*np.minimum(1,(.4-time)/.04)*.20
        impulse[pos:pos+len(time)] = tone[:,None]*[1,-.8]
    found = instrumental_rises(impulse,impulse*.8,ticks,rate,instrument=instrument)
    assert {r['slot']:r['frame']for r in found if r['event']} == targets
    assert not any(r['event']for r in instrumental_rises(
        impulse,np.roll(impulse,round(.017*rate),axis=0),ticks,rate,instrument=instrument))
    continuous = (.2*np.sin(2*np.pi*frequency*np.arange(n)/rate))[:,None]*np.array([[1.,.9]])
    assert not any(r['event']for r in instrumental_rises(
        continuous,impulse,ticks,rate,instrument=instrument))
    assert not any(r['event']for r in instrumental_rises(
        continuous,continuous*.88,ticks,rate,instrument=instrument))


def test_invalid_layer_fails_closed():
    x = np.zeros((10000,2),'float32')
    with pytest.raises(ValueError,match='Incompatible'):
        instrumental_rises(x,x[:-1],[4000],48000,instrument='bass')
    with pytest.raises(ValueError,match='Incompatible'):
        instrumental_rises(x,x,[4000],48000,instrument='vocals')


@pytest.mark.parametrize("meter", [3, 4])
def test_partial_query_preserves_subdivisions_and_stems(meter):
    from superdj.pulse_instruments import measure_accompaniment, rhythm_evidence
    from superdj.pulse_audit import scan_pulses
    rate = 48000
    ticks = np.rint((.4+np.arange(4*meter)*.140)*rate).astype(int)
    bass = np.zeros((ticks[-1]+rate//2, 2), np.float32)
    other = bass.copy()
    t = np.arange(int(.080*rate))/rate
    for j, y, f in [(0, bass, 75), (2, other, 3700), (5, other, 832), (9, bass, 100)]:
        point = ticks[j]+j*21
        y[point:point+len(t)] += (.32*np.cos(2*np.pi*t*f)*np.exp(-30*t))[:, None]
    raw = bass+other
    mask = np.arange(len(ticks)) % 3 != 2
    result = measure_accompaniment(raw, bass, other, ticks, rate, beats_per_bar=meter, mask=mask)
    for tag, y in (("bass", bass), ("other", other)):
        full = instrumental_rises(raw, y, ticks, rate, beats_per_bar=meter, instrument=tag)
        for j, row in enumerate(result[tag]):
            if mask[j]:
                assert row == full[j]
            else:
                assert row["frame"] is None and row["reason"] == "not_requested"
    empty = [dict(slot=i, guide=int(g), frame=None) for i, g in enumerate(ticks)]
    combined = rhythm_evidence(empty, result, rate)
    assert combined[0]["kind"] == "bass"
    assert combined[2]["kind"] == "unconfirmed"
    assert all(p["kind"] != "drums" for p in combined)
    assert combined[9]["frame"] == ticks[9]+9*21
    for bad in (mask[:-1], mask.astype(int), True):
        with pytest.raises(ValueError, match="boolean"):
            scan_pulses(raw, ticks, rate, mask=bad)


def test_conflict_is_reported_and_never_replaces_a_drum():
    from superdj.pulse_instruments import rhythm_evidence
    blank = [dict(slot=i, guide=i*6000+3000, frame=None) for i in range(4)]
    def entry(row, offset):
        return dict(row, frame=row["guide"]+offset, event=dict(offset=offset))
    layers = {k: list(blank) for k in ("bass", "other")}
    layers["bass"][2] = entry(blank[2], 33)
    layers["other"][2] = entry(blank[2], 70)
    conflict = rhythm_evidence(blank, layers, 48000)[2]
    assert conflict["kind"] == "competing_instruments" and conflict["frame"] is None
    assert len(conflict["evidence"]) == 2
    hits = blank.copy()
    hits[2] = entry(blank[2], -12)
    observed = rhythm_evidence(hits, layers, 48000)[2]
    assert observed["kind"] == "drums" and observed["offset_us"] == -250
    layers["other"][2] = dict(blank[2], frame=blank[2]["guide"])
    with pytest.raises(ValueError, match="position"):
        rhythm_evidence(blank, layers, 48000)
    layers["other"][2] = dict(blank[2], guide=0)
    with pytest.raises(ValueError, match="clocks"):
        rhythm_evidence(blank, layers, 48000)
