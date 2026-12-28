"""Source-only recurrence checks for quiet or ambiguous subdivisions.

A match establishes displacement against a different audible attack, never
a drum identification. Return a separate report. No input event is moved,
no new observation votes in the source analysis or the transition gate.
"""
from collections import defaultdict
from numbers import Integral

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.signal import butter, sosfiltfilt

from .pulse_consensus import context_consensus
from .review_percussion import _check_inputs


def _scores(r, samples, t, begin, end, reach):
    """Normalise each possible placement with its own energy, no grid prior."""
    count = end-begin
    template = r[t+begin:t+end]
    search = samples[:, t+begin-reach:t+end+reach]
    size = next_fast_len(search.shape[1])
    power = np.pad(np.cumsum(search.astype(float)**2, axis=1), ((0, 0), (1, 0)))
    local = power[:, count:]-power[:, :-count]
    total = max(0., float(template @ template))
    denominator = np.sqrt(np.maximum(0., local*total))
    xcorr = irfft(rfft(search, size, axis=1)*np.conj(rfft(template, size)), size, axis=1)
    # Floating FFT residue divided by a silent sliding window used to
    # produce scores greater than one, hiding a real later repeat.
    evidence = (local > count*1.e-12) & (total > count*1.e-12)
    out = np.zeros_like(denominator)
    np.divide(xcorr[:, :2*reach+1], denominator, out=out, where=evidence)
    return np.clip(out, -1., 1.)


def _windows(reference, t, samples, rate, reach):
    centre = samples.shape[1]//2
    before, end = round(.002*rate), round(.067*rate)
    split = round(.026*rate)
    exclusion = round(.001*rate)
    if min(t-before, len(reference)-t-end) < 0:
        return
    # Limit the reference to the real fragment. Shift the segment bounds
    # independently of the search aperture, without resampling the audio.
    ref = np.zeros_like(reference)
    ref[centre-before:centre+end] = reference[t-before:t+end]
    main = _scores(ref, samples, centre, -before, end, reach)
    loc = main.argmax(axis=1)
    top = main[np.arange(len(loc)), loc]
    main[np.abs(np.arange(2*reach+1)[None, :]-loc[:, None]) <= exclusion] = -1
    gaps = top-main.max(axis=1)
    # Search the union of the nominal and shifted apertures. The best
    # match must also be in their intersection so all three have the
    # same maximizer. A distant competing cycle invalidates the probe.
    inner = reach-2*round(.010375*rate)
    selected = np.flatnonzero((top >= .50) & (gaps >= .025) & (np.abs(loc-reach) < inner))
    if not len(selected):
        return
    local = []
    for u, v in ((-before, split), (split, end)):
        part = _scores(ref, samples[selected], centre, u, v, reach)
        local.append((part.argmax(axis=1)-reach, part.max(axis=1)))
    for j, k in enumerate(selected):
        times = [int(loc[k]-reach)]+[int(q[0][j]) for q in local]
        scores = [float(top[k])]+[float(q[1][j]) for q in local]
        if (min(scores) >= .40 and max(map(abs, times)) < inner
                and (max(times)-min(times))*1_000_000 <= 250*rate):
            yield int(k), times, scores, float(gaps[k])


def _contrast(a, b, t, c, rate, *, dry=None):
    def energy(x, slot, count):
        return float(np.mean(x[slot:slot+count]**2))

    def corr(u, v, channel=None):
        left = a[t+u:t+v]
        right = b[c+u:c+v]
        if channel is None:
            left, right = left.mean(axis=1), right.mean(axis=1)
        else:
            left, right = left[:, channel], right[:, channel]
        return float(left@right / max(np.sqrt((left@left)*(right@right)), 1.e-16))

    w = round(.023*rate)
    s = round(.004*rate)
    if min(t, c) < 2*w or max(t, c)+2*w > len(a):
        return
    rises = []
    for arr, loc in ((a, t), (b, c)):
        fresh = energy(arr, loc, w)
        if fresh < 1.e-10:
            return
        rises.append(fresh/max(1.e-14, energy(arr, loc-w-s, w)))
    if min(rises) < 1.25:
        return
    prior = corr(-2*w, -s)
    # Zero-phase band filters introduce pre-ringing before a repeated
    # transient in digital silence. Its correlation must not count as a
    # shared backing. Test silence on both unfiltered stereo channels.
    silent = dry is not None and all(not np.any(raw[at-2*w:at-s])
                                      for raw, at in zip(dry, (t, c)))
    if silent:
        prior = 0.
    channels = [corr(0, 2*w, k) for k in (0, 1)]
    if abs(prior) < .25 and min(channels) > .36:
        return dict(rise_power=rises, prior_correlation=prior, stereo_correlation=channels,
                    silent_prefix=silent)


def _matches(x, ticks, rate, refs, targets, meter):
    pad = round(.159*rate)
    reach = round(.064*rate)
    pool = sorted(i for i in refs.keys() | targets if pad <= ticks[i] <= len(x)-pad)
    order = {slot: j for j, slot in enumerate(pool)}
    if not pool:
        return
    tests = {}
    for j in refs:
        if j in order:
            choices = [k for k in pool if k in targets and (j-k)%4 == 0
                       and 8 <= abs(j-k) <= 32*meter]
            if choices:
                tests[j] = choices
    if not tests:
        return
    fragments = np.array([x[ticks[j]-pad:ticks[j]+pad] for j in pool])
    for low, high in ((1600, 7900), (900, 4200), (250, 1600), (60, 1100), (3000, 11900)):
        high = min(rate*.44, high)
        filt = butter(3, (low, high), btype="bandpass", fs=rate, output="sos")
        data = sosfiltfilt(filt, fragments, axis=1).astype("float32")
        mono = data.mean(axis=2)
        for peer, choices in tests.items():
            ref = order[peer]
            t = int(pad+refs[peer]-ticks[peer])
            search = mono[[order[k] for k in choices]]
            for j, offsets, scores, gap in _windows(mono[ref], t, search, rate, reach):
                slot = choices[j]
                width = min(int(q) for q in np.diff(ticks[max(slot-1, 0):slot+2]))
                if 2*max(map(abs, offsets)) >= width:
                    continue
                contrast = _contrast(data[ref], data[order[slot]], t, pad+offsets[0], rate,
                                     dry=(fragments[ref], fragments[order[slot]]))
                if contrast:
                    yield slot, dict(peer=peer, band_hz=[low, high], offsets=offsets,
                                     correlations=scores, margin=gap, **contrast)


def inspect_relative(source, passes, rate, *, origin=0, beats_per_bar=4, examine=None):
    """Keep competing rhythmic displacements separate from missing attacks."""
    if not isinstance(origin, Integral) or isinstance(origin, bool) or origin < 0:
        raise ValueError("Invalid source origin")
    stable = context_consensus(passes, rate, beats_per_bar=beats_per_bar, max_span_us=250)
    origin = int(origin)
    g = _check_inputs(source, [p["guide"]-origin for p in stable], rate, fast=True)
    rate = int(rate)
    wanted = set(range(len(g))) if examine is None else set(examine)
    if any(isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < len(g) for i in wanted):
        raise ValueError("Invalid relative review indices")
    if len(passes) < 5:
        return dict(status="insufficient_contexts", cells=[])
    blocked = {i for p in passes for i, row in enumerate(p["rows"])
               if any(row.get(k) or (row.get("event") or {}).get(k)
                      for k in ("locked", "manual", "close_pair", "clipped"))}
    minimum = (4*len(passes)+4)//5
    refs = {i: p["frame"]-origin for i, p in enumerate(stable)
            if i not in blocked and p["votes"] >= minimum}
    targets = wanted - blocked - refs.keys()
    hits = defaultdict(list)
    # Split by in-beat position to keep the working set bounded. Only
    # measured references can serve as peers, never any result below.
    for cell in range(4):
        subset = {i for i in targets if i%4 == cell}
        if not subset:
            continue
        peers = {j: t for j, t in refs.items() if j%4 == cell}
        for slot, hit in _matches(source, g, rate, peers, subset, beats_per_bar):
            hit.update(peer_frame=stable[hit["peer"]]["frame"])
            hits[slot].append(hit)
    cells = []
    for slot in sorted(targets):
        matches = hits[slot]
        offsets = [k for m in matches for k in m["offsets"]]
        span = max(offsets)-min(offsets) if offsets else None
        status = "competing" if matches else "unconfirmed"
        offset = None
        if offsets and span*1_000_000 <= 250*rate:
            # Use an actual full-window observation. Never quantize time to a tick.
            offset = min((m["offsets"][0] for m in matches),
                         key=lambda k: (sum(abs(k-t) for t in offsets), k))
            status = "relative"
        guide = stable[slot]["guide"]
        cells.append(dict(slot=int(slot), status=status, guide=guide, offset_samples=offset,
                          relative_frame=None if offset is None else guide+offset,
                          spread_samples=span, matches=matches))
    return dict(status="measured", cells=cells, reference_count=len(refs),
                scope="relative stereo recurrence only, excluded from drum votes and playback anchors")
