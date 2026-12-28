"""Measure relative timing in the stereo recording, even between attacks.

A repeated part of a recording supplies an interval. It cannot locate the
absolute start of a drum sound. Leave the onset table and its votes alone.
"""

from collections import defaultdict
from numbers import Integral

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.ndimage import gaussian_filter1d

from .pulse_clock import subdivision_guides


def _fingerprints(tape, rate, lo, hi, reach):
    """Suppress narrow tones and compare the signed upper spectrum."""
    h = tape.shape[1] // 2
    seg = tape[:, h+round(lo*rate):h+round(hi*rate)]
    n = seg.shape[1]
    # Enough zero padding for linear correlation over the requested lags.
    bins = next_fast_len(n+reach+3, real=True)
    side = np.minimum(1., np.arange(n)/(.009*rate))
    z = rfft(seg*side*side[::-1], n=bins, axis=1)
    f = np.arange(bins//2+1)*(rate/bins)
    z[:, (f < 1850) | (f > min(15200, .445*rate))] = 0
    amp = np.abs(z)
    sm = gaussian_filter1d(amp, 70*bins/rate, axis=1)
    q = z/(sm+.008*np.max(sm, axis=1)[:, None]+.003)
    power = np.abs(q)**2
    total = np.sum(power, axis=1)
    # Reject silence and narrow periodic textures before finding a maximum.
    count = total**2/np.maximum(np.sum(power*power, axis=1), 1.e-14)
    valid = (count*rate/bins >= 840) & (np.sum(amp*amp, axis=1) > (3.e-6*n)**2)
    q[~valid] = 0.
    q /= np.sqrt(2*total[:, None]/bins+1.e-16)
    return q, bins


def _peaks(spec, bins, rows, cols, reach, guard):
    ids = np.arange(-reach, reach+1)
    y = irfft(spec[cols]*spec[rows].conj(), n=bins, axis=1)
    region = y[:, ids]
    k = np.argmax(region, axis=1)
    lag = ids[k]
    peak = region[np.arange(len(k)), k]
    region[np.abs(ids[None, :]-lag[:, None]) <= guard] = -np.inf
    return np.column_stack((lag, peak, peak-region.max(axis=1)))


def _credible(t, limit):
    return (t[:, 1] >= .16) & (t[:, 2] >= .07) & (abs(t[:, 0]) < limit)


def _compare(audio, starts, sr, rows, cols, *, difference=False):
    half, reach, guard = [round(sr*t) for t in (.085, .040, .00075)]

    def tape(at):
        def component(o):
            clip = audio[o-half:o+half].astype('f8')
            if difference:
                clip[:, 1] *= -1
            return clip.mean(axis=1)

        return np.stack([component(o) for o in at])

    spec, bins = _fingerprints(tape(starts), sr, -.054, .058, reach)
    for base in range(0, len(rows), 16):
        r, c = rows[base:base+16], cols[base:base+16]
        tests = _peaks(spec, bins, r, c, reach, guard)
        keep = _credible(tests, reach-guard)
        if not np.any(keep):
            continue
        r, c, tests = r[keep], c[keep], tests[keep]
        shift = tests[:, 0].astype(int)
        # Recut symmetrically around the measured match. A real time error
        # can otherwise move an event past the edge of a flank. Both flanks
        # get the full lag search again, without a prior around zero.
        left = shift//2
        signal = tape(np.r_[starts[r]-left, starts[c]+(shift-left)])
        ix = np.arange(len(r))
        data = [tests]
        keep = np.ones(len(r), bool)
        for begin, end in ((-.082, -.004), (.004, .082)):
            segment, size = _fingerprints(signal, sr, begin, end, reach)
            t = _peaks(segment, size, ix, ix+len(r), reach, guard)
            residual = _credible(t, reach-guard)
            t[:, 0] += shift
            data.append(t)
            keep &= residual & _credible(t, reach-guard)
        z = np.stack(data, axis=1)
        keep &= np.ptp(z[:, :, 0], axis=1)*1.e6 <= sr*250
        for j in np.flatnonzero(keep):
            yield int(r[j]), int(c[j]), z[j]


def _links(x, positions, rate, meter, *, difference=False):
    steps = (2, 4, 6, 8, 12, 16, 24, 32) if meter == 4 else (3, 6, 9, 12, 18, 24)
    pad = round(rate*.085)+(round(rate*.040)+1)//2
    # Compare like subdivisions only. Bound the scratch space even for
    # 192 kHz and long review requests, without splitting any comparison.
    for part in range(4):
        g = positions[part::4]
        for lo in range(0, len(g), 24):
            stop = min(len(g), lo+24)
            ix = [i for i in range(lo, min(len(g), stop+max(steps)))
                  if pad <= g[i] <= len(x)-pad]
            loc = {i: k for k, i in enumerate(ix)}
            pairs = [(loc[i], loc[i+d]) for i in ix if i < stop
                     for d in steps if i+d in loc]
            if not pairs:
                continue
            rows, cols = np.asarray(pairs).T
            for u, v, t in _compare(x, g[ix], rate, rows, cols, difference=difference):
                lags = t[:, 0].astype(int).tolist()
                yield dict(slots=[4*ix[u]+part, 4*ix[v]+part], lag_samples=lags,
                           delta_us=round(lags[0]*1.e6/rate, 3),
                           within_250us=max(map(abs, lags))*1_000_000 <= rate*250,
                           min_correlation=round(float(t[:, 1].min()), 6),
                           min_margin=round(float(t[:, 2].min()), 6))


def _triangles(matches, rate, meter):
    """Use all three measured intervals across three distinct bars."""
    links = defaultdict(set)
    edge = {}
    for idx, item in enumerate(matches):
        i, j = item["slots"]
        links[i].add(j)
        edge[i, j] = idx
    for i, j in edge:
        for k in sorted(links[i] & links[j]):
            if len({s//(4*meter) for s in (i, j, k)}) < 3:
                continue
            ab, bc, ac = [matches[edge[e]]["lag_samples"]
                          for e in ((i, j), (j, k), (i, k))]
            # Include the extremes of every combination, even when the
            # three central peaks alone would appear perfectly consistent.
            residual = max(abs(min(ab)+min(bc)-max(ac)),
                           abs(max(ab)+max(bc)-min(ac)))
            yield dict(slots=[i, j, k], worst_samples=residual,
                       closed=residual*1_000_000 <= rate*250)


def _intervals(x, ticks, rate, meter, origin_frame, difference):
    matches = list(_links(x, ticks, rate, meter, difference=difference))
    triangles = list(_triangles(matches, rate, meter))
    cells = [dict(slot=i, guide=int(t)+int(origin_frame), links=0, closed=0, conflicts=0)
             for i, t in enumerate(ticks)]
    for edge in matches:
        for i in edge["slots"]:
            cells[i]["links"] += 1
    for triangle in triangles:
        for i in triangle["slots"]:
            cells[i]["closed" if triangle["closed"] else "conflicts"] += 1
    for c in cells:
        c["status"] = ("conflict" if c["conflicts"] else "repeated" if c["closed"]
                       else "paired" if c["links"] else "unresolved")
    return dict(cells=cells, links=matches, triangles=triangles)


def _channel_agreement(mid, side, rate):
    """Never close a triangle by joining edges from different channels."""
    left, right = [{tuple(e["slots"]): e["lag_samples"] for e in view["links"]}
                   for view in (mid, side)]
    paired = left.keys() & right.keys()
    conflicts = []
    untrusted = {i for view in (mid, side) for t in view["triangles"]
                 if not t["closed"] for i in t["slots"]}
    for edge in sorted(paired):
        offsets = left[edge]+right[edge]
        span = max(offsets)-min(offsets)
        if span*1_000_000 > 250*rate:
            conflicts.append(dict(slots=list(edge), span_samples=span))
            untrusted.update(edge)
    valid = []
    for view in (mid, side):
        valid.append({i for t in view["triangles"]
                      if t["closed"] and untrusted.isdisjoint(t["slots"]) for i in t["slots"]})
    return dict(shared_links=len(paired), conflicting_links=conflicts,
                disputed_slots=sorted(untrusted), repeated_slots=sorted(valid[0] | valid[1]),
                difference_only=sorted(valid[1]-valid[0]))


def rhythmic_intervals(source, rate, quarter_frames, *, beats_per_bar, origin_frame=0,
                       stereo_intervals=False, subdivision_frames=None):
    """Compare repeating waveform neighbourhoods, never individual hits.

    Positive delay means the second excerpt is later relative to its guide.
    A closed loop can have a large nonzero delay. The loop tests internal
    agreement of the measurements, not alignment with the intended grid.
    """
    if type(stereo_intervals) is not bool:
        raise ValueError("stereo_intervals must be a boolean")
    x = np.asarray(source)
    q = np.asarray(quarter_frames)
    if (not isinstance(rate, Integral) or not 16000 <= rate <= 192000
            or not isinstance(beats_per_bar, Integral) or beats_per_bar not in (3, 4)
            or x.ndim != 2 or x.shape[1] != 2 or x.dtype.kind != 'f'
            or q.ndim != 1 or not 2 <= len(q) <= 257):
        raise ValueError("Invalid stereo audio, clock or meter")
    rate, meter = int(rate), int(beats_per_bar)
    ticks = subdivision_guides(q, origin_frame=origin_frame, subdivision_frames=subdivision_frames)
    width = np.diff(q.astype(np.int64))
    if (q[-1] > len(x) or width.min() < .24*rate or width.max() > 2*rate
            or not np.isfinite(x).all()):
        raise ValueError("Invalid interval or recording")
    result = _intervals(x, ticks, rate, meter, origin_frame, False)
    if stereo_intervals:
        side = _intervals(x, ticks, rate, meter, origin_frame, True)
        result["agreement"] = _channel_agreement(result, side, rate)
        result["difference"] = side
    return dict(advisory_only=True, **result,
                scope="Relative intervals only. No onset, phase vote or mix approval.")
