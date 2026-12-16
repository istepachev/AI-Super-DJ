"""Verify the 'and' of each beat independently of its two quarter-note anchors."""
from __future__ import annotations

import numpy as np

from .source_deck_fronts import _bright, _change, _match, _transport


def _phase_votes(observations, i, period):
    """Project nearby *measured* native attacks. Alternate accents can differ."""
    votes = []
    for row in observations[max(0, i-8):i+9]:
        s = row.get("source_front")
        if (s is None or row.get("offset") is None or "competing_offset" in row
                or row["method"] in ("primary", "unobserved", "insufficient_context")):
            continue
        x = row["index"] - i - .5
        votes.append((x, s - x * period))
    return votes


def _native_middle(observations, i, period, rate):
    votes = _phase_votes(observations, i, period)
    # First try all neighbouring beats. With alternating kicks and claps,
    # use a stable phase of the same metrical position as the left beat.
    for group in (votes, [v for v in votes if int(v[0]+.5) % 2 == 0]):
        if len(group) < 4:
            continue
        x, y = np.array(group).T
        support = abs(y-np.median(y)) <= .00048*rate
        if (support.sum() < max(4, .70*len(group))
                or not np.any(x[support] < 0) or not np.any(x[support] > 0)):
            continue
        slope, origin = np.polyfit(x[support], y[support], 1)
        if abs(slope) <= .00009*rate:
            return int(round(origin)), int(support.sum())
    return None


def _leading(change, rate):
    """Keep the first onset when a louder layer follows a few ms later."""
    event = _bright(change, rate)
    centre = len(change)//2
    if event and event[0]-centre > .004*rate:
        # Exclude the stronger layer from the energy comparison. Never
        # create an edge by cutting the waveform before differentiation.
        early = change.copy()
        early[centre+round(.0035*rate):] = 0
        first = _bright(early, rate)
        if first and abs(first[0]-centre) < .001*rate:
            return first[0]
    return event[0] if event else None


def measure_eighths(source, deck, quarters, controls, native_bpm, rate):
    """One row per interval. Controls are local deck frames at 0, 1/4, 1/2, ...

    Only a straight, independently observable source onset and unique transfer
    can become a correction. Uncertain timing or native swing stays untouched.
    """
    frames = np.asarray(controls)
    if (rate < 16000 or not np.isfinite(native_bpm) or native_bpm <= 0
            or any(a.ndim != 2 or a.shape[1] != 2 for a in (source, deck))
            or not len(quarters) or frames.shape != (4*len(quarters)+1,)
            or frames.dtype.kind not in "iu" or frames[0] < 0 or frames[-1] > len(deck)
            or np.any(frames[1:] <= frames[:-1])
            or any(r["index"] != i or r["target"] != frames[4*i]
                   for i, r in enumerate(quarters))):
        raise ValueError("Invalid source, deck or phase controls")
    radius = round(.035*rate)
    rows = []
    for i, target in enumerate(frames[2::4]):
        target = int(target)
        row = dict(index=i, target=target, offset=None, method="unknown_phase")
        rows.append(row)
        fit = _native_middle(quarters, i, rate*60/native_bpm, rate)
        if fit is None:
            continue
        centre, support = fit
        row.update(source_mid=centre, support=support, method="insufficient_context")
        if min(centre, len(source)-centre, target, len(deck)-target) < radius:
            continue
        src = _change(source[centre-radius:centre+radius])
        dst = _change(deck[target-radius:target+radius])
        if not np.isfinite(src).all() or not np.isfinite(dst).all():
            raise ValueError("Non-finite PCM in subdivision window")
        onset = _leading(src, rate)
        row.update(method="unobserved")
        if onset is None:
            continue
        row.update(source_front=centre+onset-radius, native_offset=onset-radius)
        if abs(onset-radius) > .00035*rate:
            row.update(method="native_displacement")
            continue
        row.update(method="unconfirmed_transfer")
        match = _transport(src, dst, onset, rate)
        if not match:
            continue
        lag, score = match
        row.update(matched_offset=lag, correlation=round(score, 6))
        # Remeasure the actual output change point. The correlation maximum
        # alone may be several samples away after a speed change.
        location = target + lag
        if not radius <= location <= len(deck)-radius:
            continue
        observed = _leading(_change(deck[location-radius:location+radius]), rate)
        if observed is None or abs(observed-radius) > round(.00023*rate):
            continue
        offset = lag + observed - radius
        if abs(offset) <= .010*rate:
            row.update(method="straight_eighth", offset=offset)
    return rows


def paired_eighths(a, b):
    """Return edit tables only for shared attacks. Keep original evidence intact."""
    if not a or len(a) != len(b):
        raise ValueError("Expected two complete subdivision tables")
    left, right = [], []
    for i, (x, y) in enumerate(zip(a, b)):
        if (x["index"] != i or y["index"] != i
                or x["target"]-a[0]["target"] != y["target"]-b[0]["target"]):
            raise ValueError("Mismatched subdivision clocks")
        confirmed = all(t["method"] == "straight_eighth" and t["offset"] is not None
                        for t in (x, y))
        for rows, t in ((left, x), (right, y)):
            rows.append(t.copy() if confirmed else dict(t, offset=None, method="unpaired"))
    return left, right


def align_eighths(deck, rows, controls, rate, lock_samples):
    """Isolate each correction between the adjacent sixteenths, with guards."""
    frames = np.asarray(controls)
    if (frames.shape != (4*len(rows)+1,) or frames.dtype.kind not in "iu"
            or frames[0] < 0 or frames[-1] > len(deck) or not rows
            or np.any(frames[1:] <= frames[:-1]) or rate < 16000
            or deck.ndim != 2 or deck.shape[1] != 2 or not np.isfinite(deck).all()):
        raise ValueError("Invalid deck or phase controls")
    result = deck.copy()
    edits = []
    for i, row in enumerate(rows):
        left, k, right = map(int, frames[4*i+1:4*i+4])
        off = row["offset"]
        if (row["index"] != i or row["target"] != k
                or off is not None and (type(off) is not int or abs(off) > .010*rate
                                         or row["method"] != "straight_eighth")):
            raise ValueError("Invalid eighth-note observation")
        if not off:
            continue
        extent = min(k-left, right-k) - round(.015*rate)
        if extent < round(.060*rate):
            raise ValueError("Insufficient room to protect adjacent attacks")
        lo, hi = k-extent, k+extent
        pcm, joins = lock_samples(deck[lo:hi].copy(), rate, [(extent+off, extent)],
                                  maximum_shift_seconds=.010)
        guard = round(.010*rate)
        if (pcm.shape != deck[lo:hi].shape or not np.isfinite(pcm).all()
                or np.max(np.abs(pcm)) >= 1
                or not np.array_equal(pcm[extent-guard:extent+guard], deck[k+off-guard:k+off+guard])
                or not np.array_equal(pcm[:guard], deck[lo:lo+guard])
                or not np.array_equal(pcm[-guard:], deck[hi-guard:hi])):
            raise ValueError("Eighth-note transport damaged protected PCM")
        result[lo:hi] = pcm
        edits.append(dict(index=i, start=lo, end=hi, joins_relative_to_start=joins))
    return result, edits


def _review_front(patch, part, rate):
    if part == 2:
        return _leading(patch, rate)
    event = _bright(patch, rate)
    return int(event[0]) if event else None


def _quiet_step(change, guess, rate):
    """Require agreement of raw stereo change points across short time scales."""
    cumulative = np.r_[0., np.cumsum(np.mean(change**2, axis=1))]
    radius = round(.0018*rate)
    positions = np.arange(guess-radius, guess+radius+1)
    votes = []
    for seconds in (.0005, .0008, .001, .0012, .0016):
        h = round(seconds*rate)
        ahead = (cumulative[positions+h]-cumulative[positions])/h
        prior = (cumulative[positions]-cumulative[positions-2*h])/(2*h)
        noise = max(1e-12, .018*ahead.max())
        ratios = (ahead+noise)/(prior+noise)
        j = int(ratios.argmax())
        if j in (0, len(positions)-1) or ratios[j] < 5 or ahead[j] < 1e-10:
            continue
        level = (ahead[j]-prior[j])/np.log(ratios[j])-noise
        window = positions[j]+np.arange(-(h//2), h//2+1)
        votes.append(int(window[np.argmin(cumulative[window]-level*window)]))
    if votes:
        winner = max(votes, key=votes.count)
        if votes.count(winner) >= 4 and abs(winner-guess) <= round(.0001*rate):
            return winner
    return None


def _quiet_match(src, dst, s, rate):
    """Waveform similarity alone is not evidence that a note exists."""
    radius = len(src)//2
    if s is None:
        event = _bright(dst, rate)
        if not event:
            return None
        reverse = _transport(dst, src, event[0], rate)
        if not reverse:
            return None
        s = radius+reverse[0]
    original = _quiet_step(src, s, rate)
    if original is None:
        return None
    forward = _transport(src, dst, original, rate)
    if not forward or forward[1] < .80:
        return None
    actual = _quiet_step(dst, radius+forward[0], rate)
    if actual is None:
        return None
    reverse = _transport(dst, src, actual, rate)
    if not reverse or reverse[1] < .80 or abs(radius+reverse[0]-original) > 1:
        return None
    return original, actual-radius, forward[0], min(forward[1], reverse[1])


def _consistent_lag(src, dst, s, lag, rate):
    """Require the same unique lag across a transient and its changing tail."""
    pre, reach = round(.00064*rate), round(.0115*rate)
    centre = len(dst)//2
    strong = 0
    for seconds in (.00148, .0025, .00385, .00497, .00748, .0093, .01315):
        size = round(seconds*rate)
        position, score, other = _match(dst[centre-reach-pre:centre+reach+size],
                                        src[s-pre:s+size], round(.00045*rate))
        if (abs(position-reach-lag) > 1 or score < .65 or score < other+.15
                or position in (0, 2*reach)):
            return False
        strong += score >= .80
    return strong >= 3


def _review_middle(quarters, i, period, rate):
    """Use a bounded search centre when two nearby accent patterns alternate."""
    votes = _phase_votes(quarters, i, period)
    if len(votes) < 4:
        return None
    x, y = np.array(votes).T
    centre = np.median(y)
    # A short change of instrumentation can move the accent by about 1 ms.
    # This centre cannot certify an onset. Require evidence on both sides.
    keep = abs(y-centre) <= .00115*rate
    if (keep.sum() < max(4, .70*len(votes)) or not np.any(x[keep] < 0)
            or not np.any(x[keep] > 0)):
        return None
    return int(round(centre))


def measure_review_grid(source, deck, quarters, controls, native_bpm, rate, *, recover_repeats=()):
    """Audit each interior sixteenth, including displaced and single-deck hits.

    An observed attack isn't permission to quantize it. Keep the two offsets
    separate so that a native displacement cannot hide a new transfer error.
    """
    frames = np.asarray(controls)
    middle = measure_eighths(source, deck, quarters, frames, native_bpm, rate)
    radius = round(.035*rate)
    step = rate*60/native_bpm/4
    rows = {}
    for i, mid in enumerate(middle):
        middle_frame = mid.get("source_mid")
        if middle_frame is None:
            middle_frame = _review_middle(quarters, i, step*4, rate)
        parts = (0, 1, 2, 3) if (i > 0 and quarters[i]["offset"] is None
                                  and quarters[i]["method"] == "unobserved") else (1, 2, 3)
        for part in parts:
            slot = 4*i + part
            k = int(frames[slot])
            row = dict(slot=slot, target=k, offset=None, method="unknown_phase")
            rows[slot] = row
            if middle_frame is None:
                continue
            centre = round(middle_frame + (part-2)*step)
            row.update(source_centre=centre, method="insufficient_context")
            if min(centre, len(source)-centre, k, len(deck)-k) < radius:
                continue
            src = _change(source[centre-radius:centre+radius])
            dst = _change(deck[k-radius:k+radius])
            if not np.isfinite(src).all() or not np.isfinite(dst).all():
                raise ValueError("Non-finite subdivision PCM")
            row.update(method="unobserved")
            s = _review_front(src, part, rate)
            if part == 0 or s is None:
                quiet = _quiet_match(src, dst, s, rate)
                if quiet:
                    original, offset, lag, correlation = quiet
                    row.update(method="recovered_quarter" if not part else "observed",
                               source_front=centre+original-radius, native_offset=original-radius,
                               offset=offset, matched_offset=lag, correlation=round(correlation, 6),
                               added_offset=offset-round((original-radius)*(int(frames[4*i+4])-int(frames[4*i]))/(4*step)),
                               bidirectional=True)
                continue
            row.update(source_front=centre+s-radius, native_offset=s-radius,
                       method="unconfirmed_transfer")
            match = _transport(src, dst, s, rate)
            if match is None:
                continue
            lag, correlation = match
            row.update(matched_offset=lag, correlation=round(correlation, 6))
            position = k+lag
            if not radius <= position <= len(deck)-radius:
                continue
            # Confirm the physical change point in the stored deck, even
            # when the source itself was a few milliseconds off the grid.
            found = _review_front(_change(deck[position-radius:position+radius]), part, rate)
            if ("source_mid" not in mid and correlation >= .90
                    and _consistent_lag(src, dst, s, lag, rate)):
                # In a layered hit the deck detector can pick a later edge.
                # Seven consistent template lengths locate the source front.
                offset = lag
                row.update(consistent_lag=True)
            elif found is None or abs(found-radius) > round(.00023*rate):
                quiet = _quiet_match(src, dst, s, rate)
                if not quiet or quiet[0] != s:
                    continue
                _, offset, lag, correlation = quiet
                row.update(matched_offset=lag, correlation=round(correlation, 6), bidirectional=True)
            else:
                offset = int(lag+found-radius)
            if row["correlation"] < .80:
                row["consistent_lag"] = _consistent_lag(src, dst, s, lag, rate)
            row.update(method="observed", offset=offset,
                       added_offset=offset-round((s-radius)*(int(frames[4*i+4])-int(frames[4*i]))/(4*step)))
    for slot in sorted(set(recover_repeats)):
        if type(slot) is not int or slot not in rows or not slot % 4:
            raise ValueError("Invalid repeat search slot")
        row = rows[slot]
        # A strongly displaced native accent needs independent confirmation
        # before it can be selected in a straightened review.
        if (row["method"] in ("observed", "unconfirmed_transfer")
                and round(.007*rate) < abs(row["native_offset"]) <= round(.009*rate)
                and row.get("correlation", 0) >= .9):
            c, k = row["source_centre"], row["target"]
            s, lag = radius+row["native_offset"], row["matched_offset"]
            if _consistent_lag(_change(source[c-radius:c+radius]),
                               _change(deck[k-radius:k+radius]), s, lag, rate):
                # Use the same physical reference on both reads, even if a
                # neighbouring level change becomes visible after the edit.
                row.update(consistent_lag=True, method="observed", offset=lag)
                i = slot//4
                span = int(frames[4*i+4])-int(frames[4*i])
                row["added_offset"] = lag-round(row["native_offset"]*span/(4*step))
        recovered = _repeated_review_front(source, deck, rows, slot, rate)
        if recovered:
            i = slot//4
            span = int(frames[4*i+4])-int(frames[4*i])
            recovered["added_offset"] = recovered["offset"]-round(recovered["native_offset"]*span/(4*step))
            rows[slot] = recovered
    return rows


def _repeated_review_front(source, deck, rows, slot, rate):
    """Locate a masked attack using clear, independently measured repetitions.

    Vote in the source at two time scales, then match the winning transient
    in the deck at three lengths. Deck edits must not change the native vote.
    Only direct observations from other bars can serve as references.
    """
    row = rows[slot]
    if (not slot % 4 or row["slot"] != slot or row["offset"] is not None
            or row["method"] not in ("unobserved", "unconfirmed_transfer")):
        return None
    centre, target = row["source_centre"], row["target"]
    reach, pre, sep = (round(t*rate) for t in (.012, .0007, .00045))
    radius = round(.035*rate)
    src = _change(source[centre-radius:centre+radius])
    dst = _change(deck[target-radius:target+radius])
    if (len(src) != 2*radius or len(dst) != 2*radius or not np.isfinite(src).all()
            or not np.isfinite(dst).all()):
        raise ValueError("Invalid repeat search window")
    refs = [t for d, t in rows.items() if d % 4 == slot % 4 and d//16 != slot//16
            and t["method"] == "observed" and t.get("correlation", 0) >= .80
            and t.get("source_front") is not None and not t.get("supporting_bars")]
    if len(refs) < 3:
        return None

    def consensus(seconds):
        size = round(seconds*rate)
        votes = []
        for ref in refs:
            pos = ref["source_front"]
            template = _change(source[pos-pre-1:pos+size])[1:]
            if len(template) != size+pre:
                continue
            a, score, other = _match(src[radius-reach-pre:radius+reach+size], template, sep)
            if abs(a-reach) > round(.007*rate) or score < .28 or score < other+.075:
                continue
            votes.append((a-reach, ref["slot"]//16))
        if not votes:
            return None
        a, bars = np.array(votes).T
        tol = max(2, round(.00022*rate))
        keep = abs(a-np.median(a)) <= tol
        if keep.sum() < .72*len(a) or len(set(bars[keep])) < 3:
            return None
        return int(round(np.median(a[keep]))), set(bars[keep])

    for lengths in ((.008, .0111), (.0027, .00445)):
        first = consensus(lengths[0])
        if first is None:
            continue
        second = consensus(lengths[1])
        if second is None:
            continue
        a, bars = first
        u, others = second
        count = len(bars & others)
        if count < 3 or abs(a-u) > round(.00014*rate):
            continue
        native = int(round((a+u)/2))
        scores = []
        for size in (round(.004*rate), round(.011*rate), round(.015*rate)):
            point = radius+native
            pos, score, other = _match(dst[radius-reach-pre:radius+reach+size],
                                       src[point-pre:point+size], sep)
            if not scores:
                actual = pos-reach
            if pos in (0, 2*reach) or abs(pos-reach-actual) > 2 or score < .65 or score < other+.15:
                break
            scores.append(score)
        if len(scores) == 3 and max(scores) >= .78:
            return dict(row, method="repeat", source_front=centre+native,
                        native_offset=native, offset=actual, matched_offset=pos-reach,
                        correlation=round(min(scores), 6), supporting_bars=count)
    return None


def review_eighth_pairs(left, right):
    """Audit the entire overlap, retaining singles and missing positions."""
    slots = [s for s in left if s % 4 == 2]
    if not slots or slots != list(range(2, 4*len(slots), 4)) or slots != [s for s in right if s % 4 == 2]:
        raise ValueError("Incomplete eighth-note review")
    pairs = []
    for slot in slots:
        x, y = left[slot], right[slot]
        if (x["slot"] != slot or y["slot"] != slot
                or x["target"]-left[2]["target"] != y["target"]-right[2]["target"]):
            raise ValueError("Misaligned review controls")
        a, b = x["offset"], y["offset"]
        delta = a-b if a is not None and b is not None else None
        pairs.append(dict(slot=slot, a=a, b=b, a_minus_b=delta))
    return pairs


def review_grid_offsets(rows, slots):
    """Report each deck's outstanding offsets, even for an unpaired attack.

    The result is a diagnostic. Check the evidence and select corrections
    separately for each deck. Consult the rows for unmeasured positions.
    """
    offsets = {}
    for slot in slots:
        if type(slot) is not int or slot not in rows or rows[slot]["slot"] != slot:
            raise ValueError("Missing or mismatched review control")
        offset = rows[slot]["offset"]
        if offset is not None and offset != 0:
            offsets[slot] = offset
    return offsets


def align_review_grid(deck, rows, controls, selected, rate, lock_samples):
    """Straighten explicitly reviewed hits, with a separate guard around each.

    Slot numbers are quarter-beat control indices, local to the transition.
    No automatic widening to the other deck, the rest of the bar or the song.
    Never infer a new attack from a grid position or a hit on the other deck.
    """
    frames = np.asarray(controls)
    if (frames.ndim != 1 or len(frames) < 5 or (len(frames)-1) % 4
            or frames.dtype.kind not in "iu" or frames[0] < 0 or frames[-1] > len(deck)
            or np.any(frames[1:] <= frames[:-1]) or rate < 16000
            or deck.ndim != 2 or deck.shape[1] != 2 or not np.isfinite(deck).all()):
        raise ValueError("Invalid review PCM or control map")
    result = deck.copy()
    edits = []
    for slot in sorted(set(selected)):
        if type(slot) is not int or not 0 < slot < len(frames)-1 or slot not in rows:
            raise ValueError("Only reviewed controls may move")
        row = rows[slot]
        offset, k = row["offset"], int(frames[slot])
        repeat = row["method"] == "repeat" and row.get("supporting_bars", 0) >= 3
        if slot % 4:
            verified = row["method"] == "observed" or repeat
        else:
            verified = row["method"] == "recovered_quarter" and row.get("bidirectional")
        limit = .009 if (slot % 4 and row.get("consistent_lag") and row["correlation"] >= .9) else .007
        if (row["slot"] != slot or row["target"] != k or not verified
                or type(offset) is not int or abs(offset) > round(.012*rate)
                or not (.65 <= row["correlation"] <= 1.)
                or (row["correlation"] < .80 and not (row.get("consistent_lag") or repeat))
                or abs(row["native_offset"]) > round(limit*rate)
                or abs(offset-row["matched_offset"]) > round(.00023*rate)):
            raise ValueError("A requested edit lacks a verified source and deck onset")
        if offset == 0:
            continue
        # Half-open, disjoint cells. Keep over 80 ms around the quarter
        # notes at ordinary dance tempos, including adjacent solo hits.
        left, right = int(frames[slot-1]), int(frames[slot+1])
        extent = min((k-left)//2, (right-k)//2, round(rate*(.033 if slot % 2 else .057)))
        guard = round(.007*rate)
        if extent-abs(offset) < 3*guard:
            raise ValueError("Insufficient independent space for a review edit")
        lo, hi = k-extent, k+extent
        pcm, joins = lock_samples(deck[lo:hi].copy(), rate, [(extent+offset, extent)],
                                  maximum_shift_seconds=.012)
        if (pcm.shape != deck[lo:hi].shape or not np.isfinite(pcm).all()
                or np.max(np.abs(pcm)) >= 1
                or not np.array_equal(pcm[extent-guard:extent+guard], deck[k+offset-guard:k+offset+guard])
                or not np.array_equal(pcm[:guard], deck[lo:lo+guard])
                or not np.array_equal(pcm[-guard:], deck[hi-guard:hi])):
            raise ValueError("Review edit changed protected audio")
        result[lo:hi] = pcm
        edits.append(dict(slot=slot, start=lo, end=hi, joins_relative_to_start=joins))
    return result, edits
