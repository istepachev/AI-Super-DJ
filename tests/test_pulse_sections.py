import pytest

from superdj.pulse_sections import pair_sections
from tools import review_source_pulses as cli


def clock(n, step=24000):
    return [t*step for t in range(n+1)]


def deck(role, n, meter=4, *, holes=(), all_cells=False):
    grid = [int(g+48000) for g in clock(n)]
    views = []
    for j in range(5):
        lo = j*350
        rows = []
        for i in range(4*n):
            g = grid[0]+6000*i-lo
            ok = i not in holes and (i%4 == 0 or all_cells)
            rows.append(dict(slot=i, guide=g, frame=g+j if ok else None,
                             event=dict(offset=j) if ok else None))
        views.append(dict(start=lo, stop=grid[-1]+48000, rows=rows))
    probe = dict(status="measured", rate=48000, shift_samples=[-498,498], cells=[
        dict(slot=t["slot"], original=t["frame"], earlier=t["frame"], later=t["frame"],
             status="stable" if t["event"] else "unconfirmed") for t in views[0]["rows"]])
    return dict(source_sha256=("a" if role=="tail" else "b")*64, role=role, beats_per_bar=meter,
                rate=48000, contexts=views, phase_probe=probe, quarter_frames=grid)


@pytest.mark.parametrize("m", [3,4])
def test_every_beat_on_both_sources_and_no_implicit_shortening(m):
    a = deck("tail", 3*m, m, holes=[4])
    b = deck("head", 4*m, m, holes=[4*m*3])
    s = pair_sections(a, b, clock(2*m), first_downbeats=[0,0])
    assert s["first_quarters"] == [m,0]
    assert s["outgoing"]["rejected"][0]["missing"] == [4]
    assert s["required_per_deck"] == 2*m
    assert pair_sections(a,b,clock(3*m),first_downbeats=[0,0])["first_quarters"] is None
    h = pair_sections(a,b,clock(m),first_downbeats=[1,2],all_subdivisions=True)
    assert h["first_quarters"] is None and h["required_per_deck"] == 4*m


@pytest.mark.parametrize("cell", [0,1,2,3])
def test_full_subdivision_check_and_wrong_summary(cell):
    a, b = [deck(role, 8, all_cells=True) for role in ["tail","head"]]
    a["repeatability"] = {"summary":{"repeated":32}}
    a["phase_probe"]["cells"][cell]["later"] += 13
    s = pair_sections(a,b,clock(4),first_downbeats=[0,0],all_subdivisions=True)
    assert s["first_quarters"] == [4,0]
    assert s["outgoing"]["rejected"][0]["missing"] == [cell]
    b["contexts"] = b["contexts"][:1]
    result = pair_sections(a,b,clock(4),first_downbeats=[0,0])
    assert result["status"] == "no_verified_pair"
    assert result["incoming"]["status"] == "insufficient_contexts"


def test_invalid_or_uneditable_window():
    a,b = [deck(r, 8) for r in ["tail","head"]]
    a["contexts"][0]["rows"][8]["manual"] = True
    s = pair_sections(a,b,clock(4),first_downbeats=[0,0])
    assert s["outgoing"]["rejected"][0]["locked_conflict"] == [8]
    d = pair_sections(a,b,clock(4,12000),first_downbeats=[0,0])
    assert d["first_quarters"] is None
    assert d["incoming"]["rejected"][0]["spacing"][0]["reason"] == "compression"
    with pytest.raises(ValueError):
        pair_sections(a,b,clock(4),first_downbeats=[0,4])
    with pytest.raises(ValueError):
        pair_sections(a,b,clock(6),first_downbeats=[0,0])
    b["quarter_frames"][2] += 1
    with pytest.raises(ValueError):
        pair_sections(a,b,clock(4),first_downbeats=[0,0])


def test_command_separate_search(monkeypatch):
    air = deck("tail", 8)
    bed = deck("head", 12)
    def measured(spec, **options):
        assert spec["phase_probe"] is True
        assert "target_quarter_frames" not in spec
        return air if spec["role"] == "tail" else bed
    monkeypatch.setattr(cli, "review", measured)
    request = dict(outgoing=air, incoming=bed, target_quarter_frames=clock(4),
                   section_search=dict(first_downbeats=[0,0]))
    result = cli.review_request(request)
    assert result["advisory_only"] and result["metrics"]["first_quarters"] == [0,0]
    request["incoming"] = dict(bed, drums="precropped.wav")
    with pytest.raises(ValueError):
        cli.review_request(request)
