"""Moving tempo is a search proposal, never an onset by construction."""
import numpy as np
import pytest

from superdj.pulse_clock import subdivision_guides
from superdj.pulse_reclock import compare_search, propose_clock


def wobble(meter, *, mirror=1, rate=24000):
    n = 10*meter
    rng = np.random.default_rng(224733+meter)
    i = np.arange(n+1)
    guides = np.rint((.62+.513*i)*rate).astype(int)
    offset = mirror*(.074+.043*np.sin(2*np.pi*i/(n-1)+.21))
    quarters = guides+np.rint(offset*rate).astype(int)
    cells = subdivision_guides(quarters)
    missing = {4*3, 4*11, 4*(n-2)}
    z = np.zeros((quarters[-1]+rate, 2), dtype=np.float32)
    for k, frame in enumerate(cells):
        if k in missing or k % 4:
            continue
        t = np.arange(round(.048*rate))/rate
        transient = rng.normal(0, .14, len(t))+.43*np.sin(2*np.pi*(138*t-515*t**2)+.3)
        z[frame:frame+len(t)] += (transient*np.exp(-t/.014))[:, None]*[.86, 1.]
    x = z+.021*np.sin(np.arange(len(z))[:, None]*(2*np.pi*430/rate))*[1., -.8]
    return x, z, guides, quarters, missing


@pytest.mark.parametrize("meter,mirror", [(3, 1), (4, -1)])
def test_clock_is_predicted_for_each_held_out_quarter(meter, mirror):
    rate = 24000
    x, y, initial, known, missing = wobble(meter, mirror=mirror, rate=rate)
    old = [dict(slot=i, guide=int(f), event=None) for i, f in enumerate(subdivision_guides(initial))]
    candidate = compare_search(x, y, initial, rate, old, role="head", beats_per_bar=meter)
    assert candidate and candidate.get('method') == 'variable_search'
    assert candidate['scope'] == 'search_only'
    assert len(candidate['held_out']) == len(known)-1
    assert max(abs(np.asarray(candidate['held_out'])-known[:-1])) < .018*rate
    assert candidate['better_quarter_coverage']
    for view in candidate["validation"]:
        assert all(section["new"] > section["old"] for section in view["sections"])
    for row in candidate['rows']:
        slot = row['slot']
        if slot % 4 or slot in missing:
            assert row.get('frame') is None
        else:
            assert row["frame"] == int(known[slot//4])
    assert all(r['event'] is None for r in old)
    assert propose_clock(x, y, known, rate, role='head', beats_per_bar=meter) is None


def test_no_one_sided_or_last_section_only_clock():
    x, y, initial, _, _ = wobble(4)
    blank = np.zeros_like(y)
    assert propose_clock(x, blank, initial, 24000, role='tail') is None
    assert propose_clock(blank, y, initial, 24000, role='tail') is None
    y[:initial[25]] = 0.
    x[:initial[25]] = 0.
    assert propose_clock(x, y, initial, 24000, role='tail') is None
