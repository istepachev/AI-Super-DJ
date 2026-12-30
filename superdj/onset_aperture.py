"""Identify a previously out-of-range bright arrival after a deck preview.

The ordinary +/-10 ms detector is unchanged. For an extra observation we
must find the actual front before moving it, including its absolute source
sample, waveform match and local onset. A recovered front remains outside
the original count. Never substitute a centre for an observed sample.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np

from .attack_displacement import exact_projection
from .source_deck_fronts import measure_deck_fronts


def _read(source, deck, src, dst, rate):
    if not (0 <= src < len(source) and 0 <= dst < len(deck)):
        return
    hit = measure_deck_fronts(source, deck, [src], [dst], rate)[0]
    if (hit["method"] != "bright" or "competing_offset" in hit
            or hit["offset"] is None or hit.get("correlation", 0.) < .78):
        return
    return [int(hit["source_front"]), int(dst+hit["offset"]),
            int(dst+hit["matched_offset"]), float(hit["correlation"])]


def _prove(source, deck, first, target, rate):
    # All three coordinates must be identical across five paired centres.
    probes = []
    for seconds in (0., -.0005, .0005, -.0015, .0015):
        d = round(rate*seconds)
        mark = _read(source, deck, first+d, target+d, rate)
        if mark is None or (probes and mark[:3] != probes[0][1][:3]):
            return
        probes.append([d, mark])
    src, at, match = probes[0][1][:3]
    if (abs(first-src)*1000 > rate or abs(at-match)*4000 > rate
            or abs(at-target) > round(.0095*rate)):
        return
    # Hold the source still. Move only the observed waveform relative to
    # the fixed target; a grid-tied guess must fail this challenge.
    controls = []
    radius = round(rate*.033)
    if min(first, len(source)-first) < radius:
        return
    template = source[first-radius:first+radius]
    for seconds in (-.017, .017, -.0005, .0005):
        d = round(rate*seconds)
        centre = target-d
        if min(centre, len(deck)-centre) < radius:
            return
        translated = deck[centre-radius:centre+radius]
        mark = _read(template, translated, radius, radius, rate)
        moved = None if mark is None else [mark[0]+first-radius, mark[1]+target-radius,
                                          mark[2]+target-radius]
        if (moved is not None and
                (abs(moved[1]-at)*4000 <= rate or abs(moved[2]-match)*4000 <= rate)):
            return
        if abs(seconds) < .001 and moved != [src, at+d, match+d]:
            return
        controls.append([d, moved])
    return dict(front=src, onset=at, match=match, probes=probes, controls=controls)


def confirm(source, prior, candidate, x, y, row, edit, old, new, rate):
    """Match an extra arrival using waveform evidence on both versions."""
    if (old["method"] != "unobserved" or old["offset"] is not None
            or new["method"] != "bright" or new["offset"] is None
            or any("competing_offset" in event for event in (old, new))
            or row["status"] != "measured" or row["role"] != "drums"
            or row["slot"] != edit["slot"] or new["target"] != row["grid"]):
        return
    first, target, shift = row["source"], row["target"], edit["shift"]
    before = _prove(source, prior, first, target, rate)
    after = _prove(source, candidate, first, target, rate)
    if not before or not after:
        return
    src = after["front"]
    if (not src == before["front"] == new.get("source_front") == old.get("source_front", src)
            or after["onset"] != new["target"]+new["offset"]
            or after["match"] != new["target"]+new["matched_offset"]
            or abs(before["onset"]-row["grid"]) <= round(rate*.010)
            or before["onset"]-after["onset"] != shift
            or before["match"]-after["match"] != shift):
        return
    if ("matched_offset" in old
            and old["target"]+old["matched_offset"] != before["match"]):
        return
    if not x[0] <= src < x[-1]:
        return
    # Retain this front's own fractional phase. A neighbouring transient
    # may start at a different sample within the same drum attack.
    observed = [(0, src, "measured", True, None)]
    delta = exact_projection(observed, [row["grid"]], (x, y))[0]
    errors = [Fraction(after[k]-row["grid"])-Fraction(*delta) for k in ("onset", "match")]
    if max(map(abs, errors))*4000 > rate:
        return
    length = round(.008*rate)
    for k in ("onset", "match"):
        a, b = before[k], after[k]
        if (min(a, b, len(prior)-a, len(candidate)-b) < length
                or not np.array_equal(prior[a-length:a+length], candidate[b-length:b+length])):
            return
    return dict(before=before, after=after, phase=delta, supplementary=True,
                errors=[[v.numerator, v.denominator] for v in errors])
