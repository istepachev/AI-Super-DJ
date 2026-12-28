"""Direct remeasurement only applies to ambiguous envelope evidence."""
from copy import deepcopy

import numpy as np
import pytest

from superdj.pulse_direct import verify_coarse
from superdj.review_percussion import measure_native
from superdj.review_witness import fuse_observations


def layered(rate):
    rng = np.random.default_rng(7700916)
    ticks = np.rint((.20+.129*np.arange(12))*rate).astype(int)
    n = ticks[-1]+rate//3
    x = rng.normal(0, .002, (n, 2))
    y = rng.normal(0, .0007, x.shape)
    pts = []
    rows = []
    for j, g in enumerate(ticks):
        at = int(g+round(rate*.017*(-1)**j))
        t = np.arange(round(.046*rate))/rate
        osc = np.sin(2*np.pi*t*(395+j*417)+.62)
        body = np.exp(-t/.015)*(.22*osc+.05*rng.standard_normal(len(t)))
        x[at:at+len(t)] += body[:, None]*[.89, 1.]
        y[at:at+len(t)] += body[:, None]*[.71, .9]
        pts.append(at)
        lag = round(.00055*rate)
        unknown = j%3 == 0
        reason = "unverified" if unknown else "outer_transient" if j%3 == 1 else "dual_band_rise"
        event = None if unknown else dict(offset=int(at+lag-g), method=reason)
        rows.append(dict(guide=int(g), slot=j, frame=None if unknown else at+lag,
                         event=event, reason=reason))
    return x.astype(np.float32), y.astype(np.float32), ticks, rows, pts


@pytest.mark.parametrize("rate", [44100, 48000])
def test_intermediate_peak_is_not_the_start(rate):
    x, y, ticks, rows, truth = layered(rate)
    saved = deepcopy(rows)
    out = verify_coarse(x, y, ticks, rate, 3, rows)
    assert rows == saved
    for j, row in enumerate(out):
        assert row["frame"] is not None
        assert row["frame"] == row["guide"]+row["event"]["offset"]
        assert abs(row["frame"]-truth[j])*1e6 <= 250*rate


def test_direct_does_not_overwrite_locks_or_bridge_unrelated_layers():
    x, y, g, rows, _ = layered(48000)
    rows[0]["locked"] = rows[1]["manual"] = rows[2]["clipped"] = True
    rows[4].update(reason="digital_start")
    old = deepcopy(rows)
    out = verify_coarse(x, y, g, 48000, 3, rows)
    assert all(out[i] == old[i] for i in [0, 1, 2, 4])
    assert rows == old
    assert verify_coarse(x, np.roll(y, 530, axis=0), g, 48000, 3, rows) == old
    assert verify_coarse(x, np.zeros_like(y), g, 48000, 3, rows) == old


def test_sparse_positions_keep_their_indices_and_cannot_vote_for_others():
    x, y, g, rows, _ = layered(48000)
    mask = np.arange(len(g)) % 2 == 0
    get = lambda z: measure_native(z, g, 48000, fast=True, direct_mask=mask)
    raw, layer = get(x), get(y)
    pairs = fuse_observations(x, y, raw, layer, 48000, fast=True)
    for data in [raw, layer, pairs]:
        assert [u["guide"] for u in data] == list(g)
        assert [u["slot"] for u in data] == list(range(len(g)))
        assert all(u["reason"] == "not_examined" and not u.get("event")
                   for u in data[1::2])
    with pytest.raises(ValueError):
        measure_native(x, g, 48000, direct_mask=mask[:4])
    with pytest.raises(ValueError):
        measure_native(x, g, 48000, direct_mask=mask.astype(int))


def test_close_pair_proof_does_not_transfer_to_another_neighbour():
    from superdj.pulse_direct import _spaced

    items = [dict(frame=28822, event={"method": "local_prediction"}),
             dict(frame=29943, event={"method": "noise_change", "close_pair": True})]
    assert _spaced(items, items, 1, 44100)
    for shift in (-1, 1, 500, 1122):
        changed = [dict(items[0], frame=28822+shift), items[1]]
        assert not _spaced(items, changed, 1, 44100)
    assert not _spaced(items, [dict(items[0], event=None), items[1]], 1, 44100)
    items[1]["frame"] = 28822+500
    assert not _spaced(items, items, 1, 44100)
    items[1]["frame"] = 29943
    items[1]["event"].pop("close_pair")
    assert not _spaced(items, items, 1, 44100)
