"""Protect early percussion and validate clipped starts against other bars."""
from copy import deepcopy

import numpy as np
from scipy.signal import sosfiltfilt

from .review_families import _mapmany
from .review_witness import _sos, support


def _first_pair(raw, isolated, late, rate):
    ms = rate / 1000
    def strong(c):
        return (c["bands"] >= 3 and c["rise_db"] >= 12 and c["strength"] >= 24
                and c["level_db"] >= -42)
    pairs = []
    for a in raw.get("candidates", ()):
        if not strong(a) or not 1.2*ms < late - a["offset"] < 8.0*ms:
            continue
        for b in isolated.get("candidates", ()):
            if strong(b) and abs(a["offset"]-b["offset"]) < .40*ms:
                pairs.append((a, b))
    if pairs:
        return max(pairs, key=lambda p: min(p[0]["strength"], p[1]["strength"]))


def keep_leading_hits(source, drums, raw, isolated, events, rate, *, drum_start=0, beats_per_bar=4):
    """A repeated later peak cannot displace a consistent direct leading edge."""
    if beats_per_bar not in (3, 4) or not isinstance(beats_per_bar, (int, np.integer)):
        raise ValueError("Expected 3 or 4 quarters per bar")
    if not len(raw) == len(isolated) == len(events):
        raise ValueError("Mismatched analysis lengths")
    result = deepcopy(events)
    spans = {}
    width = round(rate * .050)
    for t in range(0, len(raw), 4):
        row = result[t]
        current = row.get("event")
        if not current or current["method"] not in ("dual_repeat", "recurrent"):
            continue
        if (raw[t]["guide"] != row["guide"] or
                isolated[t]["guide"] + drum_start != row["guide"]):
            raise ValueError("Mismatched analysis clocks")
        pair = _first_pair(raw[t], isolated[t], current["offset"], rate)
        if not pair:
            continue
        x, y = pair
        k = row["guide"] + x["offset"]
        h = k - drum_start
        if h < width or h+width > len(drums):
            continue
        checks = support(source[k-width:k+width], drums[h-width:h+width], rate)
        if len(checks) >= 3:
            spans[t] = (current["offset"] - x["offset"], x, y, checks)
    for t, (gap, x, y, checks) in spans.items():
        peers = [j for j, v in spans.items()
                 if j//(4 * beats_per_bar) != t//(4 * beats_per_bar) and abs(gap-v[0]) < .0006*rate]
        if len(peers) < 8 or len({j//(4 * beats_per_bar) for j in peers}) < 3:
            continue
        row = result[t]
        event = dict(method="leading_repeat", offset=x["offset"], matches=checks,
                     previous=row["event"], source=x, isolated=y, peers=peers)
        row.update(event=event, frame=row["guide"]+x["offset"], reason=event["method"])
    return result


def _vote(matches, rate, *, beats_per_bar=4):
    """Select a cross-bar consensus without using distance to the grid."""
    candidates = []
    for band in sorted({m["band"] for m in matches}):
        group = [m for m in matches if m["band"] == band]
        for item in group:
            near = [m for m in group if abs(m["shift"]-item["shift"]) <= .00022*rate]
            bars = {m["slot"]//(4 * beats_per_bar) for m in near}
            if len(bars) < 3:
                continue
            other = [m for m in matches if m["band"] != band
                     and abs(m["shift"]-item["shift"]) <= .00022*rate
                     and m["score"] >= .59]
            if len(near) >= 8 and np.median([m["score"] for m in near]) >= .50:
                quality = len(bars) + .1*len(near)
            elif (len(near) >= 3 and min(m["score"] for m in near) >= .58
                  and len({m["slot"]//(4 * beats_per_bar) for m in other}) >= 2):
                quality = len(bars)
            else:
                continue
            centre = np.median([m["shift"] for m in near])
            best = min(near, key=lambda m: (abs(m["shift"]-centre), -m["score"]))
            candidates.append((quality, best, near))
    if not candidates:
        return None
    quality, winner, group = max(candidates, key=lambda v: (v[0], v[1]["score"]))
    if any(abs(m["shift"]-winner["shift"]) > .0006*rate and score >= .8*quality
           for score, m, _ in candidates):
        return None
    return dict(method="clipped_repeat", offset=winner["shift"], band=winner["band"],
                peers=group)


def check_clipped_start(source, drums, events, rate, *, beats_per_bar=4):
    """Check an entrance cropped at sample zero without inventing a pre-roll.

    Search on two window lengths, in both the WAV and drum estimate.
    Only other bars can establish that a clipped sound belongs to a
    repeated percussion family. Negative estimates remain censored.
    """
    if beats_per_bar not in (3, 4) or not isinstance(beats_per_bar, (int, np.integer)):
        raise ValueError("Expected 3 or 4 quarters per bar")
    if not events or events[0]["guide"] != 0 or events[0].get("event"):
        return None
    reach, length = round(.038*rate), round(.030*rate)
    n = 2*reach+length
    if min(len(source), len(drums)) < n:
        return None
    peers = [(r["slot"], r["frame"]) for r in events[16::4] if r.get("event")
             and reach <= r["frame"] <= min(len(source), len(drums))-reach-length][:64]
    if len(peers) < 3 or np.mean(drums[:round(.012*rate)].astype(float)**2) < .0001:
        return None
    stacks = [np.stack([x[k-reach:k+reach+length] for _, k in peers]+[x[:n]])
              for x in (source, drums)]
    matches = []
    for low, high in ((65, 800), (460, 2300), (2200, 8200), (6000, 16500)):
        if low >= rate*.40:
            continue
        observations = []
        for group in stacks:
            b = sosfiltfilt(_sos(rate,low,high),group,axis=1)
            for duration in (.012, .024):
                first, last = round(.001*rate), round(duration*rate)
                ref = b[-1,first:last]
                if np.mean(ref**2) < 1.e-8:
                    break
                observations.append(_mapmany(b[:-1,first:last+2*reach], ref, reach, rate))
        if len(observations) < 4:
            continue
        for (t, _), values in zip(peers, np.stack(observations, axis=1)):
            if (min(values[:,1]) > .40 and min(values[:,2]) > .10
                    and np.ptp(values[:,0]) < .00031*rate):
                lags = values[:,0]
                k = int(np.argmin(abs(lags-np.median(lags))))
                matches.append(dict(slot=t, band=low, shift=-int(lags[k]),
                                    score=float(min(values[:,1]))))
    event = _vote(matches,rate, beats_per_bar=beats_per_bar)
    if event and -.00025*rate <= event["offset"] <= .008*rate:
        return event
    return None


def stabilize_hits(source, drums, raw, isolated, events, rate, *, drum_start=0, beats_per_bar=4):
    """Keep a present edge distinct from an inaccessible pre-trim position."""
    if beats_per_bar not in (3, 4) or not isinstance(beats_per_bar, (int, np.integer)):
        raise ValueError("Expected 3 or 4 quarters per bar")
    from .review_sweep_phase import refine_sweep_phase
    result = refine_sweep_phase(source, drums, events, rate, drum_start=drum_start, beats_per_bar=beats_per_bar)
    result = keep_leading_hits(source, drums, raw, isolated, result, rate, drum_start=drum_start, beats_per_bar=beats_per_bar)
    if drum_start == 0:
        clipped = check_clipped_start(source, drums, result, rate, beats_per_bar=beats_per_bar)
        if clipped:
            if clipped["offset"] >= 0:
                result[0].update(frame=clipped["offset"], event=clipped, reason=clipped["method"])
            else:
                result[0].update(clipped=clipped, reason="present_at_trim")
    return result
