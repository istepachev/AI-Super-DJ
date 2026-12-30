"""Confirm the direction and tail of held-out, recurring audio."""

import numpy as np

from .attack_continuity import discontinuity
from .pulse_texture import _VIEWS, _agreement, _patch, _whiten
from .review_families import _mapmany


def _sustain(source, positions, views, anchor, rate):
    """Check time direction and match the later decay, outside the central burst."""
    # The outer search uses at most 67 ms. These smaller recordings are
    # inside its 100 ms context even for the outermost candidate.
    width = round(.032*rate)
    reach, flank = round(.018*rate), round(.003*rate)
    left, right = -round(.003*rate), round(.012*rate)
    before, after = round(.005*rate), round(.016*rate)
    choices = [[] for _ in positions]
    for name in _VIEWS:
        base = _patch(source, positions, width, name)
        for whiten, data in enumerate((base, _whiten(base, rate))):
            template = views[name][whiten][0]
            mid = len(template)//2+anchor
            kernel = template[mid+left:mid+right, None]
            span = slice(width+left-reach, width+right+reach)
            forward = _mapmany(data[:, span, None], kernel, reach, rate)
            # A time-reversed waveform has reversed, negated first differences.
            backward = _mapmany(-data[:, ::-1][:, span, None], kernel, reach, rate)
            late = _mapmany(data[:, width+before-flank:width+after+flank, None],
                            template[mid+before:mid+after, None], flank, rate)
            advantage = forward[:, 1]-backward[:, 1]
            ok = ((np.abs(forward[:, 0])*1_000_000 <= rate*250)
                  & (forward[:, 1] >= .25) & (advantage > .04)
                  & (late[:, 1] >= .20)
                  & (np.abs(forward[:, 0]-late[:, 0])*1_000_000 <= rate*50))
            for i in np.flatnonzero(ok):
                choices[i].append(dict(component=name, whitened=bool(whiten),
                    lag=int(forward[i, 0]), tail=int(late[i, 0]),
                    forward=float(forward[i, 1]), reverse=float(backward[i, 1]),
                    decay=float(late[i, 1])))
    return [max(group, key=lambda t: t["forward"]*t["decay"], default=None)
            for group in choices]


def _outer_decay(source, positions, views, anchor, rate):
    """Check a later, independent portion of a strong repeated sound.

    A 4 ms central edit can reach the start of the first decay check
    if it moves the apparent onset by almost 4 ms. This second check
    begins 9 ms from that new estimate. It is performed on raw slopes
    to avoid spectral whitening spreading the edit beyond its edges.
    """
    half = round(.032*rate)
    reach = round(.005*rate)
    lo, hi = round(.009*rate), round(.020*rate)
    found = [[] for _ in positions]
    for name in _VIEWS:
        wave = _patch(source, positions, half, name)
        template = views[name][0][0]
        centre = len(template)//2+anchor
        kernel = template[centre+lo:centre+hi, None]
        if len(kernel) != hi-lo or np.sum(kernel*kernel) <= 1.e-12:
            continue
        tape = wave[:, half+lo-reach:half+hi+reach, None]
        measured = _mapmany(tape, kernel, reach, rate)
        for i, (lag, peak, margin, z) in enumerate(measured):
            if peak >= .35 and margin >= .10 and z >= 5 and abs(lag) < reach:
                found[i].append(dict(component=name, lag=int(lag), peak=float(peak),
                                     margin=float(margin), significance=float(z)))
    return found


def _confirm(source, at, views, anchor, rate):
    """Iterate from the long-window estimate to a reproducible local match."""
    positions = np.asarray(at, dtype=np.int64)
    centres = positions.copy()
    active = np.arange(len(positions))
    results = {}
    for _ in range(3):
        if not len(active):
            break
        matches = _sustain(source, centres[active], views, anchor, rate)
        again = []
        for i, hit in zip(active, matches):
            if hit is None:
                continue
            if not hit["lag"]:
                results[int(i)] = dict(hit, adjustment=int(centres[i]-positions[i]))
                continue
            centres[i] += hit["lag"]
            if abs(centres[i]-positions[i])*1_000_000 <= 250*rate:
                again.append(i)
        active = np.asarray(again, dtype=int)
    if results:
        checks = _outer_decay(source, centres[list(results)], views, anchor, rate)
        for i, corroboration in zip(list(results), checks):
            if any(abs(q["lag"])*4000 > rate for q in corroboration):
                del results[i]
            else:
                results[i]["outer"] = corroboration
    return results


def _longer_match(base, template, anchor, lag, rate):
    """Keep the original search width. Require two stronger decay fits.

    A louder rival may suppress an otherwise clear short match. A weak
    short match is never sufficient. Both longer kernels must win the
    entire search on their own, at the same sample as the short one.
    """
    half, reach = round(.100*rate), round(.067*rate)
    left = -round(.003*rate)
    evidence = []
    for seconds in (.016, .020):
        right = round(seconds*rate)
        kernel = template[anchor+left:anchor+right]
        if len(kernel) != right-left or np.sum(kernel*kernel) <= 1.e-12:
            return []
        search = base[None, half+left-reach:half+right+reach, None]
        shift, peak, margin, z = _mapmany(search, kernel[:, None], reach, rate)[0]
        if int(shift) != lag or peak < .32 or margin < .06 or z < 5:
            return []
        evidence.append(dict(lag=lag, end=right, peak=float(peak), margin=float(margin),
                             significance=float(z)))
    return evidence


def _discover(source, ticks, rate, models):
    """Propose at most one placement per slot and model from a wide search."""
    radius, reach = round(.100*rate), round(.067*rate)
    left, right = -round(.003*rate), round(.012*rate)
    groups = {}
    extended = {}
    for component in _VIEWS:
        base = _patch(source, ticks, radius, component)
        for whiten, data in enumerate((base, _whiten(base, rate))):
            bank = data[:, radius+left-reach:radius+right+reach, None]
            for j, (evidence, views) in enumerate(models):
                ref = views[component][whiten][0]
                anchor = len(ref)//2+evidence["anchors"][0]
                kernel = ref[anchor+left:anchor+right]
                if len(kernel) != right-left or np.sum(kernel*kernel) <= 1.e-12:
                    continue
                peaks = _mapmany(bank, kernel[:, None], reach, rate)
                ok = (peaks[:, 1] >= .26) & (peaks[:, 2] >= .04) & (peaks[:, 3] >= 5)
                for i in np.flatnonzero(ok):
                    groups.setdefault((j, int(i)), []).append(peaks[i])
                    lag, score, gap, _ = peaks[i]
                    if score >= .32 and gap < .06:
                        proof = _longer_match(data[i], ref, anchor, int(lag), rate)
                        if proof:
                            extended[j, int(i), int(lag)] = dict(
                                component=component, whitened=bool(whiten), checks=proof)
    for (model, i), peaks in groups.items():
        # A conflicting peak in another projection may be a different
        # instrument. Test every separated proposal independently on the
        # held-out waveform. A proposal alone is never a measured event.
        candidates = sorted(peaks, key=lambda p: -p[1])
        while candidates:
            best = candidates[0]
            supported = [p for p in candidates if
                         abs(int(best[0])-int(p[0]))*1_000_000 <= rate*250]
            candidates = [p for p in candidates if
                          abs(int(best[0])-int(p[0]))*1_000_000 > rate*250]
            strong = [int(p[0]) for p in supported if p[1] >= .32 and p[2] >= .06]
            if strong and (max(strong)-min(strong))*1_000_000 <= 250*rate:
                yield model, i, int(best[0]), dict(score=float(best[1]),
                    margin=float(best[2]), intervals=strong)
            elif not strong and (model, i, int(best[0])) in extended:
                extra = extended[model, i, int(best[0])]
                yield model, i, int(best[0]), dict(score=float(best[1]),
                    margin=float(best[2]), intervals=[int(best[0])], extended=extra)


def _local_checks(source, points, views, anchors, rate):
    """Use exactly the same local waveform when the signal moves on the clock."""
    found = [[] for _ in points]
    for name in _VIEWS:
        base = _patch(source, points, round(.032*rate), name)
        for whiten, data in enumerate((base, _whiten(base, rate))):
            for i, record in _agreement(data, views[name][whiten], anchors, rate, base, span=.015):
                found[i].append(dict(component=name, whitened=bool(whiten), **record))
    return found


def find_repeats(source, ticks, rate, models):
    results = {}
    if not models:
        return results
    inside = max(2, round(.000125*rate))
    width = max(1, round(32*48000/rate))
    for start in range(0, len(ticks), width):
        times = ticks[start:start+width]
        groups = {}
        for j, i, offset, wide in _discover(source, times, rate, models):
            groups.setdefault(j, []).append((i+start, offset, wide))
        for model, records in groups.items():
            evidence, views = models[model]
            centres = [int(ticks[i])+offset for i, offset, _ in records]
            proof = _confirm(source, centres, views, evidence["anchors"][0], rate)
            if not proof:
                continue
            points = [centres[j]+tail["adjustment"] for j, tail in proof.items()]
            tests = _local_checks(source, points, views, evidence["anchors"], rate)
            for (j, tail), at, checks in zip(proof.items(), points, tests):
                # Multiple views of the same two channels do not count as
                # independent votes. Retain all of their lag estimates.
                if (len({q["component"] for q in checks}) < 2 or
                        not any(q["strong"] for q in checks) or
                        not any(q["present"] for q in checks)):
                    # A short local search sometimes has too little background
                    # to estimate a noise floor. Require six full-width
                    # unwhitened matches on those views instead.
                    i, offset, wide = records[j]
                    estimate = at-int(ticks[i])
                    for name in _VIEWS:
                        if any(c["component"] == name for c in checks):
                            continue
                        base = _patch(source, ticks[i:i+1], round(.10*rate), name)
                        for _, extra in _agreement(base, views[name][0], evidence["anchors"],
                                                   rate, base, span=.067):
                            relative = [lag-estimate for lag in extra["lags"]]
                            if max(abs(x) for x in relative)*1_000_000 <= rate*250:
                                extra["lags"] = relative
                                checks.append(dict(component=name, whitened=False,
                                                   extended=True, **extra))
                    if (len({q["component"] for q in checks}) < 2 or
                            not any(q["strong"] for q in checks) or
                            not any(q["present"] for q in checks)):
                        continue
                i, offset, wide = records[j]
                estimate = at-int(ticks[i])
                lags = [offset, estimate, estimate+tail["tail"], *wide["intervals"]]
                lags.extend(estimate+q["lag"] for q in tail["outer"])
                for record in checks:
                    record["lags"] = [estimate+lag for lag in record["lags"]]
                    lags.extend(record["lags"])
                if (max(lags)-min(lags))*1_000_000 > 250*rate:
                    continue
                # A cut creates two clicks. Require energy inside the centre.
                pulse = source[at-inside:at+inside+1].astype(float)
                if np.mean(np.diff(pulse, axis=0)**2) < 1.e-10:
                    continue
                if discontinuity(source, at, rate):
                    continue
                results.setdefault(i, []).append(dict(model=model, offset=estimate,
                    bounds=[min(lags), max(lags)], checks=checks, direction=tail, wide=wide))
    # A model cannot locate two distinct reference points in one slot
    # without adjudication. Withhold conflicting proposals.
    output = {}
    for i, group in results.items():
        by_model = {}
        for match in group:
            by_model.setdefault(match["model"], {})[match["offset"]] = match
        retained = [next(iter(options.values())) for options in by_model.values() if len(options) == 1]
        if retained:
            output[i] = retained
    return output
