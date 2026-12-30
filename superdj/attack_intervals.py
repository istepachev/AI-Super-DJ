"""Cross-check spacing without turning a measured interval into an attack.

Use both chronological directions as the starting recording. A change at
the edge of a long crop can defeat both. In that case scan smaller windows
on both sides, keeping the complete lag search and the same quality gates.
No ruler times, reference answers or previous offsets enter the search.
"""
from __future__ import annotations

import numpy as np

from .pulse_companions import _integer
from .pulse_spacing import _lags, _summary


def _match_pass(left, right, rate, reach, spans):
    trials = []
    for span in spans:
        direct = _lags(left, right, span, reach, rate)
        shifts = direct[:, 0].astype(int)
        reverse = _lags(right, left, span, reach, rate, centres=shifts)
        reverse[:, 0] = shifts-reverse[:, 0]
        trials.extend((direct, reverse))
    return np.stack(trials, axis=1)


def _directions(left, right, rate, reach, spans):
    forward = _match_pass(left, right, rate, reach, spans)
    backward = _match_pass(right, left, rate, reach, spans)
    backward[:, :, 0] *= -1
    return forward, backward


def _accept(obs, rate, reach):
    """The same acoustic margins, significance and total span as the primary route."""
    lags = obs[:, 0].astype(int).tolist()
    score, margin, z, active = obs[:, 1:].min(axis=0)
    if (not active or score < .48 or margin < .07 or z < 5
            or max(abs(t) for t in lags) >= reach
            or (max(lags)-min(lags))*4000 > rate):
        return None
    return dict(lags=lags, score=float(score), margin=float(margin), z=float(z))


def _collect(records, rate, label):
    values = [lag for record in records for lag in record["lags"]]
    if (max(values)-min(values))*4000 > rate:
        return None
    return dict(reference=label, lags=values[:4], corroboration=values,
                **{k: min(p[k] for p in records) for k in ("score", "margin", "z")})


def _crop_centres(reference, target, deltas, spans, reach, rate):
    """Locate a shared patch, without narrowing the subsequent lag search.

    Use the strongest coherent region of each recording independently.
    A transient exactly on a crop edge can otherwise appear or disappear
    on a shift of one sample. This first estimate only chooses a *crop*.
    """
    half = reference.shape[1]//2
    extent = half-reach
    valid = np.arange(-extent, extent)
    samples = reference[:, half+valid]
    aligned = target[np.arange(len(reference))[:, None], half+valid+deltas[:, None]]
    cross = np.einsum("ijk,ijk->ij", samples, aligned)
    a = np.einsum("ijk,ijk->ij", samples, samples)
    b = np.einsum("ijk,ijk->ij", aligned, aligned)
    energy = np.stack((a, b, cross))
    sums = np.cumsum(energy, axis=2)
    sums = np.pad(sums, ((0, 0), (0, 0), (1, 0)))
    # Include the extremes even at odd sample rates.
    for span in spans:
        n = 2*(extent-span)
        starts = np.unique(np.r_[np.arange(0, n, max(1, round(rate*.001))), n])
        u, v, w = sums[:, :, starts+2*span]-sums[:, :, starts]
        score = w/np.sqrt(np.maximum(1.e-20, u*v))
        yield span, starts[np.argmax(score, axis=1)]-extent+span


def _shifted(left, right, rate, reach, directions):
    """Require two distinct supports *per recording*, each verified on return."""
    votes = [[] for _ in left]
    # The lag of the strongest original reciprocal scan only chooses crops.
    # It never counts as a vote, nor can it restrict the full search radius.
    scans = np.concatenate(directions, axis=1)
    strength = np.minimum(scans[:, :, 1], scans[:, :, 2]+.3)
    deltas = scans[np.arange(len(left)), strength.argmax(axis=1), 0].astype(int)
    deltas = np.clip(deltas, -reach, reach)
    for sign, a, b in ((1, left, right), (-1, right, left)):
        spans = [round(ms*rate/1000) for ms in (52, 59, 68, 75, 84, 93, 45, 34, 26, 19, 13)]
        for span, shifts in _crop_centres(a, b, sign*deltas, spans, reach, rate):
            # Never mix a shorter fragment into an already complete set
            # of long observations. Require multiple distinct supporting
            # widths even when a sound lies at the very edge of a window.
            if span < round(.052*rate):
                selected = np.flatnonzero([sum(p["side"] == sign for p in group) < 2
                                           for group in votes])
                if not len(selected):
                    break
            else:
                selected = np.arange(len(a))
            indices = a.shape[1]//2 + shifts[selected, None] + np.arange(-span-reach, span+reach)
            idx = selected[:, None]
            obs = _match_pass(a[idx, indices], b[idx, indices], rate, reach, (span,))
            obs[:, :, 0] *= sign
            for i, pair in zip(selected, obs):
                hit = _accept(pair, rate, reach)
                if hit is not None:
                    votes[i].append(dict(shift=int(shifts[i]), samples=span, side=sign, **hit))
    return votes


def _recheck(left, right, rate, reach, anchors, votes):
    """Distinguish a core repetition from changes at the edge of a long crop.

    Keep full observations, including any span that failed. A local
    interval has to pass three extra fixed widths in both orders and
    both return searches, or four independent content-selected crops on
    each recording. Neither result certifies the conflicting outer audio.
    """
    before = np.vstack(anchors)
    broad = before[:, 0].astype(int).tolist()
    record = None
    if all(sum(p["side"] == side for p in votes) >= 2 for side in (-1, 1)):
        confirmations = [_accept(pair, rate, reach) for pair in before.reshape(4, 2, 5)]
        record = _collect(votes+[p for p in confirmations if p], rate, "alternate")
        if record:
            record["crop_shifts"] = [p["shift"] for p in votes]
            record["crop_spans"] = [p["samples"] for p in votes]
            record["crop_sides"] = [p["side"] for p in votes]
    if record and max(record["crop_spans"]) < round(.052*rate):
        # A near-symmetric short click can survive a reversal. Withhold a
        # short-only match if the opposite time direction is better supported
        # by a longer, independently verified stereo segment.
        spans = (round(.070*rate), round(.110*rate))
        reverse = _directions(left, -right[:, ::-1], rate, reach, spans)
        for group in np.vstack([v[0] for v in reverse]).reshape(4, 2, 5):
            mirror = _accept(group, rate, reach)
            if mirror and mirror["score"] >= record["score"]:
                return None
    if record:
        all_times = record["corroboration"]+broad
        conflict = (max(all_times)-min(all_times))*4000 > rate
        if not conflict:
            return dict(record, centred=broad, weak_peak_conflict=False)
        # A long window can mask the wanted sound with a *different*
        # louder neighbour. Never waive a strong contradictory comparison.
        # Require the centre itself and both directions to be consistent.
        central = before[[0, 1, 4, 5], 0].astype(int).tolist()
        samples = central+record["corroboration"]
        if ((max(samples)-min(samples))*4000 <= rate
                and all(sum(p["side"] == side for p in votes) >= 4 for side in (-1, 1))):
            return dict(record, centred=broad, weak_peak_conflict=False,
                        outer_disagreement=True, corroboration=samples, reference="local_crops")
    # Independent core route. The entire reach is searched on every pass.
    spans = tuple(round(ms*rate/1000) for ms in (55, 70, 80))
    observed = _directions(left, right, rate, reach, spans)
    core = _accept(np.vstack([v[0] for v in observed]), rate, reach)
    if core:
        q = _collect([core], rate, "local_core")
        return dict(q, centred=broad, outer_disagreement=True,
                    independent_core_samples=list(spans), weak_peak_conflict=False)
    if record:
        return dict(record, centred=broad, weak_peak_conflict=True)

    # Keep a duration-specific observation separate from the tempo fit
    # when a short, spectrally narrow component has its own delay. Require
    # four longer supports per direction and agreement of all eight
    # original full-width peaks, including the low confidence ones.
    extended = [p for p in votes if p["samples"] >= round(.055*rate)]
    if not all(sum(p["side"] == side for p in extended) >= 4 for side in (-1, 1)):
        return None
    large = _collect(extended, rate, "long_crops")
    if large:
        samples = large["corroboration"]+broad
        if (max(samples)-min(samples))*4000 <= rate:
            return dict(large, centred=broad, outer_disagreement=True,
                        weak_peak_conflict=False, corroboration=samples, all_crops=votes)


def _measure(x, pairs, ticks, rate, reach):
    length = round(.110*rate)
    radius = length+reach
    indices = np.arange(-radius-1, radius)
    width = max(1, round(12*48000/rate))
    for k in range(0, len(pairs), width):
        subset = pairs[k:k+width]
        i, j = np.asarray(subset).T
        left = np.diff(x[ticks[i, None]+indices].astype(float), axis=1)
        right = np.diff(x[ticks[j, None]+indices].astype(float), axis=1)
        dirs = _directions(left, right, rate, reach, (round(.070*rate), length))
        candidates = {}
        uncertain = []
        for pos, (fwd, back) in enumerate(zip(*dirs)):
            a, b = [_accept(order, rate, reach) for order in (fwd, back)]
            if a or b:
                label = "both" if a and b else "earlier" if a else "later"
                record = _collect([q for q in (a, b) if q], rate, label)
                if record:
                    candidates[pos] = record
                    continue
                # Preserve the disagreement. Recheck the core independently.
            if (np.max(np.abs(left[pos])) >= 1.e-5
                    and np.max(np.abs(right[pos])) >= 1.e-5
                    and any(z[1] >= .20 and z[3] >= 3 for z in np.vstack((fwd, back)))):
                uncertain.append(pos)
        if uncertain:
            groups = _shifted(left[uncertain], right[uncertain], rate, reach,
                              [z[uncertain] for z in dirs])
            for pos, group in zip(uncertain, groups):
                record = _recheck(left[pos:pos+1], right[pos:pos+1], rate, reach,
                                  [z[pos] for z in dirs], group)
                if record:
                    candidates[pos] = record
        for pos, record in sorted(candidates.items()):
            u, v = subset[pos]
            yield dict(first=u, second=v, guide_gap=int(ticks[v]-ticks[u]), **record)


def interval_review(source, quarters, rate, *, beats_per_bar):
    """Use one sample guide per quarter, excluding any end marker.

    The test sees the original stereo waveform alone. Compare similar bar
    locations in both directions. Keep raw conflicting intervals for review.
    """
    rate, meter = _integer(rate), _integer(beats_per_bar)
    q = np.asarray(quarters)
    if (not 16000 <= rate <= 192000 or meter not in (3, 4)
            or not isinstance(source, np.ndarray) or source.ndim != 2 or source.shape[1] != 2
            or source.dtype.kind != "f" or q.ndim != 1 or q.dtype.kind not in "iu"
            or not len(q) or q[0] < 0 or int(np.max(q)) >= len(source)
            or np.any(np.diff(q.astype(np.int64)) < .24*rate)
            or not np.isfinite(source).all()):
        raise ValueError("Invalid source, timing or meter")
    ticks = q.astype(np.int64)
    # Even adjacent bars from different folds must not share a sample.
    half = (int(np.min(np.diff(ticks)))-1)//2 if len(q) > 1 else round(rate*.12)
    reach = min(round(rate*.095), half-round(.110*rate))
    radius = round(rate*.110)+reach
    pairs = [(i, i+d*meter) for d in (1, 2, 4, 8)
             for i in range(len(ticks)-d*meter)
             if ticks[i] > radius and ticks[i+d*meter]+radius <= len(source)]
    links = list(_measure(source, pairs, ticks, rate, reach))
    # Keep measured intervals with conflicting outer peaks out of the
    # period estimate. All lags are published, including the conflict.
    accepted = [dict(s, lags=s["corroboration"]) for s in links if not (s.get("weak_peak_conflict") or s.get("outer_disagreement"))]
    stats = _summary(accepted, rate, meter)
    if "checked" in stats:
        stats["checked"] = sum((p["first"]//meter-p["second"]//meter) % 2 == 0
                               for p in accepted)
    return dict(advisory_only=True, examined=len(pairs), links=links, summary=stats,
                conflicts=len(links)-len(accepted),
                scope="recurring interval only, excluded from beat detection")
