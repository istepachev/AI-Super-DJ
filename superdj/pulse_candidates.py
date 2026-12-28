"""Audit several real onsets in a cell, independently of their discovery order.

A corroborated alternative remains a distinct measurement. It is never a
second vote in the primary consensus or an instruction to snap the deck.
"""
from .pulse_consensus import _integer, _select
from .pulse_precision import precision_report


def extras(row, index, length):
    """Only explicit waveform-validated secondary evidence, in crop time."""
    if row.get("clipped") or (row.get("event") or {}).get("clipped"):
        return []
    found = []
    for p in row.get("secondary_onsets", ()):
        proof = p.get("validation") or (p.get("waveforms") and p.get("broadband_delay"))
        if (p.get("action") != "additional" or not proof
                or not p.get("source_method") or _integer(p["slot"]) != index):
            raise ValueError("Unexpected additional onset")
        t = _integer(p["frame"])
        if not 0 <= t < length:
            raise ValueError("Secondary onset outside its source crop")
        found.append(t)
    return sorted(set(found))


def _context(pass_, index, guide, step):
    row = pass_["rows"][index]
    start, stop = pass_["start"], pass_["stop"]
    if row.get("clipped") or (row.get("event") or {}).get("clipped"):
        return []
    results = [(start+t, start, True) for t in extras(row, index, stop-start)]
    if row.get("frame") is not None:
        results.append((start+int(row["frame"]), start, False))
    return sorted(v for v in results if 2*abs(v[0]-guide) < step)


def _shifted(entry, side, head, guide, delta, step):
    samples = list(entry["additional"][side])
    if entry[side] is not None:
        samples.append(entry[side])
    out = []
    for v in samples:
        t = _integer(v)+head["start"]
        if not head["start"] <= t < head["stop"]:
            raise ValueError("Phase observation outside its crop")
        if 2*abs(t-guide-delta) < step:
            out.append(t)
    return sorted(set(out))


def _one(samples, earlier, later, value, limit, required):
    def nearby(seq):
        return [v for v in seq if abs(v-value) <= limit]
    trials = [nearby(earlier), nearby(later)]
    if any(len(side) != 1 for side in trials):
        return
    votes = []
    for obs in samples:
        matched = [entry for entry in obs if abs(entry[0]-value) <= limit]
        if len(matched) > 1:
            return  # Two candidates on a single pass cannot endorse each other.
        votes.extend(matched)
    # Use the same tie rule as the primary clock, without preferring the
    # primary or secondary designation. Resolve only recorded samples.
    group = _select(sorted((f, start, False) for f, start, _ in votes), required, limit)
    if not group:
        return
    chosen, members = group
    starts = {s for _, s, _ in members}
    if not samples[0] or samples[0][0][1] not in starts:
        return
    alt = [start for _, start, extra in votes if extra and start in starts]
    if not alt:
        return
    times = [f for f, _, _ in members]+[v[0] for v in trials]
    lo, hi = min(times), max(times)
    if hi-lo > limit:
        return
    return dict(frame=chosen, context_starts=sorted(starts), additional_starts=sorted(alt),
                corroborating_frames=[lo, hi], span_samples=hi-lo,
                earlier=trials[0][0], later=trials[1][0])


def inspect_candidates(passes, probe, rate, *, beats_per_bar=4):
    """Report extra front families even if the primary and secondary swapped."""
    baseline = precision_report(passes, probe, rate, beats_per_bar=beats_per_bar)
    if baseline["status"] != "measured":
        return dict(status=baseline["status"], cells=[])
    if any("additional" not in p for p in probe["cells"]):
        return dict(status="missing_shifted_alternatives", cells=[])
    limit = rate*250//1_000_000
    ticks = [row["guide"] for row in baseline["cells"]]
    cells = []
    for i, guide in enumerate(ticks):
        step = min(abs(guide-ticks[j]) for j in (i-1, i+1) if 0 <= j < len(ticks))
        head, entry = passes[0], probe["cells"][i]
        if (extras(head["rows"][i], i, head["stop"]-head["start"])
                != entry["additional"]["original"]):
            raise ValueError("Different original candidate list")
        samples = [_context(p, i, guide, step) for p in passes]
        before, after = probe["shift_samples"]
        left = _shifted(entry, "earlier", head, guide, before, step)
        right = _shifted(entry, "later", head, guide, after, step)
        original = baseline["cells"][i]
        stable = original["status"] in ("within_250us", "same_sample")
        for value, _, _ in samples[0]:
            if 2*(abs(value-guide)+after) >= step:
                continue
            agreed = _one(samples, left, right, value, limit, baseline["required_contexts"])
            if not agreed:
                continue
            if stable and abs(original["frame"]-agreed["frame"]) <= limit:
                continue
            cells.append(dict(agreed, slot=i, bar=original["bar"], beat=original["beat"],
                              subdivision=i%4, guide=guide, prior_status=original["status"],
                              primary=original["frame"], prior_stable=stable))
    return dict(status="measured", cells=cells,
                scope="Additional verified times, separate from the primary clock",
                slots=len(set(p["slot"] for p in cells)), events=len(cells))


def _direct(trial, index, prior, rate):
    """Check corroboration of a single stereo time without judging musical role."""
    if (not trial or trial.get("slot") != index or trial.get("action") != "additional"
            or trial.get("prior_frame") != prior or not trial.get("source_method")
            or not trial.get("drum_method") or not (trial.get("validation") or
            (trial.get("waveforms") and trial.get("broadband_delay")))):
        return None
    repeats = trial.get("trials") or ()
    if len(repeats) < 2:
        return None
    frame = _integer(trial["frame"])
    times = [frame]+[_integer(t) for t in repeats]
    if min(times) < 0 or (max(times)-min(times))*1_000_000 > 250*rate:
        return None
    return frame


def listen_first(row, rate):
    """Choose one measured front to inspect. Never return an inferred beat.

    This is a ranking of *waveform evidence*. A primary event confirmed
    independently on both signals, or an edit, has priority. Otherwise
    inspect a doubly measured onset before a band envelope. If two such
    arrivals compete, the first detector's actual observation can break
    a tie, but a grid tick cannot. Never change the source row or clock.
    """
    rate = _integer(rate)
    if rate <= 0:
        raise ValueError("Invalid sample rate")
    i = _integer(row["slot"])
    event = row.get("event") or {}
    if row.get("clipped") or event.get("clipped"):
        return None
    primary = row.get("frame")
    if primary is not None:
        primary = _integer(primary)
        if primary < 0:
            raise ValueError("Negative primary sample")
    if any(row.get(k) or event.get(k) for k in ("manual", "locked", "close_pair")):
        return primary
    # Other receipts may be lists of envelope lags across bars.
    # Those are not independently validated stereo arrival times.
    if primary is not None and (row.get("reason") in (
            "joint_stereo", "projected_stereo", "original_stereo", "recurring_slope")
            or event.get("method") in ("joint_stereo", "projected_stereo",
                                       "original_stereo", "recurring_slope")):
        return primary
    candidates = {_direct(p, i, primary, rate) for p in row.get("secondary_onsets", ())}
    candidates.discard(None)
    if len(candidates) == 1:
        return candidates.pop()
    if primary is None or not candidates:
        return primary
    distances = sorted((abs(t-primary), t) for t in candidates)
    if (distances[1][0]-distances[0][0])*1_000_000 <= 250*rate:
        return primary
    return distances[0][1]


def inspection_cues(passes, precision, candidates):
    """First-listen points for review, restricted to fully remeasured times."""
    if (precision.get("status") != "measured" or candidates.get("status") != "measured"):
        return dict(status="insufficient_evidence", cells=[])
    rate = precision["rate"]
    required = precision["required_contexts"]
    if len(passes) < 5 or len({p["start"] for p in passes}) != len(passes):
        raise ValueError("Expected distinct source crops")
    alternatives = {}
    for c in candidates["cells"]:
        alternatives.setdefault(c["slot"], []).append(c)
    cells = []
    for i, orig in enumerate(precision["cells"]):
        if i not in alternatives:
            continue
        choices = []
        blocked = False
        for p in passes:
            row = p["rows"][i]
            if row["slot"] != i or p["start"]+row["guide"] != orig["guide"]:
                raise ValueError("Mismatched first-listen clock")
            blocked |= any(row.get(k) or (row.get("event") or {}).get(k)
                           for k in ("manual", "locked", "close_pair"))
            t = listen_first(row, rate)
            if t is not None and not 0 <= t < p["stop"]-p["start"]:
                raise ValueError("First-listen measurement outside source crop")
            choices.append(None if t is None else t+p["start"])
        supported = []
        if not blocked:
            for c in alternatives[i]:
                lo, hi = c["corroborating_frames"]
                votes = sum(t is not None and lo <= t <= hi for t in choices)
                if (votes >= required and choices[0] is not None and lo <= choices[0] <= hi
                        and (hi-lo)*1_000_000 <= 250*rate):
                    supported.append(c["frame"])
        primary = orig["frame"] if orig["status"] in ("same_sample", "within_250us") else None
        first = supported[0] if len(supported) == 1 else primary
        cells.append(dict(slot=i, first=first, original=primary,
                          candidates=[c["frame"] for c in alternatives[i]],
                          changed=first is not None and first != primary))
    return dict(status="measured", cells=cells,
                scope="Review only. No vote, clock change, or mix approval.")
