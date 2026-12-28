"""Confirm the source attack independently of separator pre-ringing.

The first sample of a separated waveform can precede the cause in the
original file. Use the original estimate only if it survives early/late
searches and the stereo waveforms validate it. Never manufacture a hit at
the target grid position.
"""
import numpy as np

from .pulse_coherence import confirm, contrast
from .pulse_cross_power import weak_partial
from .pulse_joint import _guard, _locate
from .pulse_delay import aligned, waveform_needs_delay
from .pulse_partial import partial_onset
from .pulse_tonal_edge import carrier_onset


def _power_ratio(before, after):
    return float(10*np.log10(max(1.e-14, np.mean(after**2))/max(1.e-14, np.mean(before**2))))


def rise_levels(x, t, rate):
    """Measure power separately for waveform and first differences."""
    w = round(.015*rate)
    if t-w < 1 or t+w > len(x):
        return ()
    raw = x[t-w-1:t+w].astype(float)
    rise = []
    for z in (raw[1:], np.diff(raw, axis=0)):
        for duration, gap in ((.001, 0), (.005, .0003), (.013, .0017)):
            n = round(duration*rate)
            pad = round(gap*rate)
            rise.append(_power_ratio(z[w-n-pad:w-pad], z[w:w+n]))
    return rise


def clean_floor(y, t, rate):
    """Check that the isolated track has a steady, uncoloured noise floor.

    Use this only to decide which timing measurement to trust. Pre-echo
    and musical bleed make an apparent earlier isolated rise unreliable.
    """
    if t < round(.018*rate):
        return False
    quiet = y[t-round(.018*rate):t-round(.002*rate)].astype(float)
    if np.max(abs(quiet)) < 1.e-7:
        return True
    b = len(quiet)//2
    # A previous decay can end inside this window. A growing floor,
    # particularly before a snare, is a warning for separation pre-echo.
    if _power_ratio(quiet[:b], quiet[b:]) > 2.:
        return False
    s = np.fft.rfft(quiet*np.hanning(len(quiet))[:, None], axis=0)
    power = (abs(s)**2).sum(axis=1)+1.e-16
    return bool(np.exp(np.log(power).mean()) >= .38*power.mean())


def isolated_attack(y, t, rate):
    """Require a dominant rising component, including the first 2 ms.

    Only used in the absence of a precise source onset. A loud tail or a
    separator halo with a gradual fade-in does not qualify as a sharp edge.
    """
    for duration in (.002, .004, .008):
        n = round(rate*duration)
        if t < n or t+n > len(y):
            return False
        rise = _power_ratio(y[t-n:t].astype(float), y[t:t+n].astype(float))
        if rise < 15.:
            return False
    fresh = y[t:t+round(.010*rate)].astype(float)
    power = np.linalg.eigvalsh(fresh.T@fresh)
    return bool(power[1] > 45.*max(power[0], 1.e-12))


def strong_edge(x, hit, rate):
    t = hit.get("frame")
    if t is None or hit["reason"] == "variance":
        return False
    levels = rise_levels(x, t, rate)
    if not levels or max(levels) < 8.:
        return False
    evidence = hit.get("evidence") or {}
    return max(levels) >= 12. or max(evidence.get("innovation", 0), evidence.get("level", 0)) >= 20.


def _weak_trial(x, hit, rate):
    """A secondary check for lower-contrast, non-random transients."""
    t = hit.get("frame")
    if t is None:
        return
    levels = rise_levels(x, t, rate)
    evidence = hit.get("evidence") or {}
    if not levels:
        return
    if hit["reason"] == "isolated_step" and max(levels) >= 3.:
        return "shock"
    if hit["reason"] == "variance" and max(levels) >= 12.:
        return "partial"
    if hit["reason"] in ("step", "impulse", "spectrum") and max(levels) >= 5.:
        if hit["reason"] == "spectrum":
            if evidence.get("concentration", 0.) < .55:
                return
            fit = evidence.get("stereo") or {}
            if fit.get("residual", 1.) > .9 or fit.get("initial_error", 1.) > .72:
                return
        return "contrast"


def stable_source(x, g, rate, candidates):
    """Require a genuine independent attack across both displaced clocks."""
    stamps = {i: [int(v)] for i, v in candidates.items()}
    distance = round(.003875*rate)
    for shift in (-distance, distance):
        if not stamps:
            break
        mask = np.zeros(len(g), dtype=bool)
        mask[list(stamps)] = True
        hits = _locate(x, g, rate, mask, shift, True)
        for i in list(stamps):
            if i not in hits:
                del stamps[i]
                continue
            stamps[i].append(int(hits[i]))
    return stamps


def consensus_source(x, g, rate, candidates):
    """Check time stability when the pitch fit has a weak, competing mode.

    The centre must belong to a compact majority cluster. Preserve all trials
    in the receipt. A distant competing hit or a missing measurement cannot
    be converted into a timing vote.
    """
    attempts = stable_source(x, g, rate, candidates)
    resolve = {}
    verified = {}
    for i, stamps in attempts.items():
        span = max(stamps)-min(stamps)
        if span*1.e6 <= 100*rate:
            verified[i] = stamps, stamps
        elif span*1.e6 <= 1000*rate:
            resolve[i] = stamps
    if not resolve:
        return verified
    mask = np.zeros(len(g), dtype=bool)
    mask[list(resolve)] = True
    for ms in (1., 2.275, 6.5):
        distance = round(ms*rate/1000)
        for shift in (-distance, distance):
            more = _locate(x, g, rate, mask, shift, True)
            for i, stamps in resolve.items():
                stamps.append(more.get(i))
    for i, stamps in resolve.items():
        if None in stamps or (max(stamps)-min(stamps))*1.e6 > 1000*rate:
            continue
        t = stamps[0]
        agree = [s for s in stamps if abs(s-t)*1.e6 <= 50*rate]
        if (len(agree) < 5 or (max(agree)-min(agree))*1.e6 > 100*rate
                or not any(s in agree for s in stamps[1::2])
                or not any(s in agree for s in stamps[2::2])):
            continue
        verified[i] = agree, stamps
    return verified


def transfer(x, y, g, rows, raw, rate, offset):
    """Use a stable source edge as the time reference, retain independent proof."""
    earlier = {}
    extra = {}
    keep = set()
    for i, hit in enumerate(raw):
        if not strong_edge(x, hit, rate):
            trial = _weak_trial(x, hit, rate)
            if not trial:
                continue
            extra[i] = trial
        t = hit["frame"]
        prior = rows[i].get("frame")
        if prior is not None and abs(t+offset-prior)*1.e6 <= 250*rate:
            keep.add(i)
            if (abs(t+offset-prior)*1.e6 <= 140*rate or clean_floor(y, prior-offset, rate)
                    or i in extra or rows[i].get("reason") not in
                    ("multiband", "masked_waveform", "bright_attack", "stereo_rise")):
                continue
        earlier[i] = t
    proposed = []
    for i, (stamps, attempts) in consensus_source(x, g, rate, earlier).items():
        span = max(stamps)-min(stamps)
        t = stamps[0]
        edge = extra.get(i)
        if edge == "partial":
            support = weak_partial(x, y, t, rate)
        else:
            wave = _guard(x, y, t, rate)
            support = dict(method="waveform", matches=wave) if wave else confirm(x, y, t, rate)
            if not support:
                support = weak_partial(x, y, t, rate)
        if edge == "shock":
            if not support or support["method"] != "waveform" or span > 1:
                continue
        if edge == "contrast":
            levels = rise_levels(y, t, rate)
            if not levels or max(levels[:3]) < 6.:
                if not support or support["method"] != "phase_onset":
                    support = None
            if support and levels:
                support["layer_rise_db"] = max(levels[:3])
        if not support:
            support = partial_onset(x, y, t, rate)
        if support:
            strict = edge in ("partial", "shock") or support["method"] == "partial_onset"
            if support["method"] == "waveform":
                strict |= waveform_needs_delay(support["matches"], rate, raw[i]["reason"])
            if not aligned(x, y, t, rate, support, require=strict):
                continue
        else:
            # For a heavily suppressed note the carrier phase alone is
            # ambiguous. Verify the surrounding clock and the rise separately.
            prior = rows[i].get("frame")
            if prior is not None and abs(t+offset-prior) <= .003*rate:
                continue
            support = carrier_onset(x, y, t, rate)
            if not support:
                continue
        if len(attempts) > len(stamps):
            support["all_source_trials"] = [s+offset for s in attempts]
        prior = rows[i].get("frame")
        f = int(t+offset)
        kind = "additional" if prior is not None and abs(f-prior) > .003*rate else (
            "new" if prior is None else "refinement")
        proposed.append(dict(slot=i, frame=f, action=kind, prior_frame=prior, validation=support,
                             source_method=raw[i]["reason"], drum_method=support["method"],
                             timing_reference="original", trials=[s+offset for s in stamps],
                             spread_us=round(span*1.e6/rate, 3)))
        keep.add(i)
    return proposed, keep


def movable_rise(row):
    """Only envelope fits and recurrence medians can carry separator bias."""
    event = row.get("event") or {}
    if (row.get("frame") is None or row.get("bass_body")
            or any(row.get(k) or event.get(k) for k in (
                "locked", "manual", "clipped", "close_pair", "chirp_fit", "physical_start", "proof"))):
        return False
    if row.get("reason") == "verified_ramp":
        return bool(event.get("crossings") and event.get("stereo_correlation") is not None)
    if row.get("reason") == "common_edge":
        return bool(event.get("peers") and event.get("matches"))
    return False


def original_rises(x, y, g, observed, raw, rate, offset, skip):
    """Undo small pre-echo/bleed errors without moving a verified physical edge.

    A contaminated layer may skew a ramp or repeat fit in either direction.
    Require a rising source and layer, independent source localizations with
    a shifted search centre, and a near-zero signed audio delay. Keep the
    old time when there is silence or a steady noise floor before the hit.
    """
    candidates = {}
    for i, row in enumerate(observed):
        if i in skip or not movable_rise(row):
            continue
        hit = raw[i]
        t = hit.get("frame")
        if t is None or hit["reason"] not in ("impulse", "spectrum", "noise", "step"):
            continue
        dt = int(t+offset-row["frame"])
        if not 150*rate <= abs(dt)*1.e6 <= 1600*rate:
            continue
        if not clean_floor(y, row["frame"]-offset, rate):
            candidates[i] = int(t)
    reports = []
    for i, stamps in stable_source(x, g, rate, candidates).items():
        span = max(stamps)-min(stamps)
        if span*1.e6 > 50*rate:
            continue
        t = stamps[0]
        layer, source = rise_levels(y, t, rate), rise_levels(x, t, rate)
        if not layer or not source or min(max(layer), max(source)) < 6.:
            continue
        wave = _guard(x, y, t, rate)
        if wave:
            support = dict(method="waveform", matches=wave)
        else:
            support = weak_partial(x, y, t, rate)
            if not support:
                continue
            partial = partial_onset(x, y, t, rate)
            if not partial:
                continue
            support["partial_confirmation"] = partial
        if (not aligned(x, y, t, rate, support, require=True)
                or abs(support["broadband_delay"]["lag"])*1.e6 > 50*rate):
            continue
        support.update(layer_rise_db=max(layer), source_rise_db=max(source))
        reports.append(dict(slot=i, frame=int(t+offset), action="source_rise",
                            prior_frame=observed[i]["frame"], validation=support,
                            timing_reference="original", source_method=raw[i]["reason"],
                            drum_method=support["method"], trials=[s+offset for s in stamps],
                            spread_us=round(span*1.e6/rate, 3)))
    return reports
