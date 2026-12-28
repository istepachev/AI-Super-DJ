"""Two-signal timing for drum attacks that do not dominate the full mix.

Recover from a late threshold only with a fresh, stable isolated edge and a
unique waveform match in the untouched recording. Preserve distant events,
timing provenance, and explicit user locks on every path.
"""
import numpy as np

from .pulse_coherence import confirm, contrast
from .pulse_delay import aligned
from . import (pulse_bass_rise, pulse_conflict, pulse_corners, pulse_doublet,
               pulse_layer, pulse_noise_rise, pulse_side)
from .pulse_joint import _guard, _integrate, _protected, checked_span, compare_candidates
from .pulse_native_edge import (clean_floor, isolated_attack, movable_rise,
                                original_rises, stable_source, transfer)
from .pulse_spatial import local_fits, source_fronts
from .pulse_projection import _template


def _coarse(row):
    e = row.get("event") or {}
    if (row.get("bass_body") or any(row.get(k) or e.get(k)
            for k in ("locked", "manual", "clipped", "close_pair", "chirp_fit"))):
        return
    if row.get("frame") is None:
        return
    if (row.get("reason") in ("local_prediction", "verified_ramp")
            and e.get("crossings") and e.get("stereo_correlation") is not None):
        return "ramp"
    if row.get("reason") == "sweep" and e.get("sweep") and e.get("latencies"):
        return "sweep"
    if (row.get("reason") in ("multiband", "stereo_rise") and e.get("raw_agreement")
            and e.get("matches")):
        return "threshold"
    if row.get("reason") == "masked_waveform" and e.get("support") and not e.get("raw_agreement"):
        return "threshold"


def _others(row):
    """Allow a second instrument, never overwrite a precise or locked time."""
    e = row.get("event") or {}
    if any(row.get(k) or e.get(k) for k in ("locked", "manual", "clipped", "close_pair")):
        return False
    if row.get("bass_body"):
        return bool(row["bass_body"].get("corroborated"))
    return row.get("frame") is not None and bool(e)


def _leading_sweep(row, p, rate):
    """Distinguish a source transient from the later sustained bass rise.

    The isolated clock uses the centre of a 3 ms power average. Its
    uncertainty cannot identify a second instrument. For a leading front
    inside half of that support require both waveform views, a broadband
    delay check, independent low-band windows and stable source timing.
    """
    event = row["event"]
    body = event["sweep"]
    gap = body["offset"]-(p["frame"]-row["frame"])
    if not 0 < gap <= round(.003*rate)//2 or body.get("rise_db", 0) < 24.:
        return False
    if (p.get("source_method") != "spectrum" or p.get("drum_method") != "waveform"
            or p.get("timing_reference") != "original"):
        return False
    trial = p.get("trials", [])
    if (len(trial) < 3 or trial[0] != p["frame"]
            or (max(trial)-min(trial))*1_000_000 > 50*rate):
        return False
    limits = event.get("latencies") or []
    if (len(limits) < 2 or any(abs(lag)*1.e6 > 125*rate or score < .94 or margin < .25
                              for lag, score, margin in limits)):
        return False
    proof = p.get("validation") or {}
    delay = proof.get("broadband_delay") or {}
    if (proof.get("method") != "waveform" or abs(delay.get("lag", rate))*1.e6 > 50*rate
            or len(delay.get("matches", [])) < 2):
        return False
    for name in ("white", "slope"):
        view = (proof.get("matches") or {}).get(name) or {}
        lags = view.get("lag_samples", [])
        if (len(lags) < 3 or max(map(abs, lags))*1.e6 > 50*rate
                or view.get("min_correlation", 0.) < .70 or view.get("min_margin", 0.) < .15):
            return False
    return True


def _same_attack(row, p, rate):
    """A window centre can precede its own bass onset by several milliseconds."""
    if _coarse(row) != "sweep" or p["drum_method"] in ("phase_onset", "partial_onset"):
        return False
    delta = p["frame"]-int(row["frame"])
    body = row["event"]["sweep"]
    return (0 < delta <= .005*rate and body.get("spread", rate) <= .0005*rate
            and body.get("offset") is not None
            and (abs(delta-body["offset"]) <= .001*rate or _leading_sweep(row, p, rate))
            and p["source_method"] in ("step", "spectrum", "isolated_step"))


def _sweep_time(y, attempts, rate, row, offset):
    """Measure the ramp at three origins and compare to the native pitch sweep.

    The coarse correlation is centred on the start of its analysis window.
    The pitch detector also records the distance from that centre to the hit.
    Only a consistent, independently measured rise can replace the centre.
    """
    event = row["event"]
    body = event["sweep"]
    if body.get("offset") is None or body.get("spread", float("inf")) > rate*.0005:
        return
    predicted = int(row["frame"])-offset+body["offset"]
    times = []
    for pos in attempts:
        if contrast(y, pos, rate) is None:
            return
        try:
            fit = _template(y, pos, rate)
        except np.linalg.LinAlgError:
            return
        if not fit or fit[2]["peak_hz"] > 260 or fit[2]["error"] > .12:
            return
        times.append(pos+fit[2]["fit_delay"])
    if (max(times)-min(times))*1.e6 > 100*rate:
        return
    chosen = int(np.median(times))
    if abs(chosen-predicted)*1.e6 > 250*rate:
        return
    return chosen, times


def _action(y, row, t, rate, offset):
    previous = row.get("frame")
    if previous is None:
        return "new"
    delta = t+offset-int(previous)
    special = _coarse(row)
    if special == "ramp":
        return
    if special == "threshold":
        if -.0015*rate <= delta < -.00015*rate:
            return "threshold"
        return
    if abs(delta)*1.e6 <= 250*rate:
        return
    if special == "sweep":
        if not 0 < delta <= .004*rate:
            return
        before = y[t-delta:t-round(.00025*rate)].astype(float)
        fresh = y[t:t+round(rate*.006)].astype(float)
        if len(before) and np.mean(fresh*fresh) >= 80*np.mean(before*before):
            return "sweep"
        return
    return "additional" if abs(delta) > .003*rate else "refinement"


def _projections(x, y, rows, g, rate, offset, skip, layers):
    candidates, actions = {}, {}
    for i, layer in enumerate(layers):
        t = layer.get("frame")
        if i in skip or t is None or contrast(y, t, rate) is None:
            continue
        action = _action(y, rows[i], t, rate, offset)
        if (action and isolated_attack(y, t, rate)
                and (action == "sweep" or clean_floor(y, t, rate))):
            candidates[i], actions[i] = t, action
    reports = []
    for i, tries in stable_source(y, g, rate, candidates).items():
        t = tries[0]
        times = tries
        if actions[i] == "sweep":
            rise = _sweep_time(y, tries, rate, rows[i], offset)
            if not rise:
                continue
            t, times = rise
            if _action(y, rows[i], t, rate, offset) != "sweep":
                continue
            stride = min(np.diff(g[max(i-1, 0):i+2]))
            if 2*abs(t-int(g[i])) >= stride:
                continue
        elif (max(tries)-min(tries))*1.e6 > 100*rate:
            continue
        waveforms = _guard(x, y, t, rate)
        if waveforms:
            proof = dict(method="waveform", matches=waveforms)
        else:
            proof = confirm(x, y, t, rate)
        if not proof:
            continue
        if actions[i] == "threshold":
            if not waveforms or layers[i]["reason"] not in ("noise", "variance", "impulse"):
                continue
            second = confirm(x, y, t, rate)
            if not second or second["method"] != "spectral_coherence":
                continue
            proof["frequency_check"] = second
        if not aligned(x, y, t, rate, proof):
            continue
        if actions[i] == "sweep":
            proof["detector_times"] = [s+offset for s in tries]
        reports.append(dict(slot=i, frame=t+offset, action=actions[i], source_method=proof["method"],
                            drum_method=layers[i]["reason"], prior_frame=rows[i].get("frame"),
                            trials=[p+offset for p in times], validation=proof,
                            rise_db=contrast(y, t, rate),
                            spread_us=round((max(times)-min(times))*1.e6/rate, 3)))
    return reports


@local_fits()
def corroborated_edges(source, drums, rows, rate, *, drum_start=0, full=True, source_review=None):
    """Provide measurements with alternatives kept distinct from replacements."""
    x, g, offset = checked_span(source, drums, rows, rate, drum_start)
    eligible = np.array([not _protected(row) or _coarse(row) is not None or _others(row) for row in rows])
    if not eligible.any():
        return []
    # The physical confirmation always needs the fine source fit, even in
    # a short review. Do it once and reuse both channel measurements.
    raw = source_fronts(x, g, rate, mask=eligible)
    if source_review is not None:
        source_review.extend(raw)
    use_layer = eligible.copy()
    trusted = set()
    for i, row in enumerate(rows):
        if _protected(row) and not _coarse(row):
            use_layer[i] = False
        if not eligible[i] or row.get("frame") is None:
            continue
        t = row["frame"]-offset
        p = raw[i].get("frame")
        if (_coarse(row) in ("threshold", "ramp") and clean_floor(drums, t, rate)
                and (p is None or abs(p-t) <= .003*rate)):
            trusted.add(i)
        elif p is not None and abs(p-t)*1.e6 <= 250*rate and _coarse(row) != "sweep":
            use_layer[i] = False
    layers = source_fronts(drums, g, rate, mask=use_layer)
    direct = compare_candidates(x, drums, rows, rate, g, offset, raw, layers, full)
    # If the existing observation and the isolated onset coincide, do not
    # move an accepted time to a neighbouring, less certain source sample.
    direct = [p for p in direct if p["action"] != "refinement" or
              abs(p["trials"][1]-p["prior_frame"])*1.e6 > 250*rate]
    skip = {p["slot"] for p in direct}
    usable = [p if i not in trusted and i not in skip else {} for i, p in enumerate(raw)]
    proposals, keep = transfer(x, drums, g, rows, usable, rate, offset)
    physical = []
    for p in proposals:
        i = p["slot"]
        row = rows[i]
        if _same_attack(row, p, rate):
            p["action"] = "sweep"
        elif row.get("bass_body"):
            if abs(p["frame"]-row["bass_body"]["region"]) <= .008*rate:
                continue
            p["action"] = "additional"
        elif _coarse(row) == "ramp" and p["action"] != "additional":
            # The isolated ramp can precede the physical source due to
            # ringing. Correct only short, strongly corroborated offsets.
            advance = p["frame"]-int(row["frame"])
            if (not 0 < advance <= .001*rate or p["drum_method"] != "waveform"
                    or contrast(drums, p["frame"]-offset, rate) is None):
                keep.discard(i)
                continue
            p["action"] = "ramp"
        elif (_protected(row) and _coarse(row) != "threshold" and p["action"] != "additional"):
            keep.discard(i)
            continue
        physical.append(p)
    # For a bass sweep the ramp fit and the pitch fall are two distinct
    # timing observations. A stable agreement between the two supersedes
    # the less specific stereo onset, particularly on a loud backing.
    skip.update(i for i in keep if _coarse(rows[i]) != "sweep")
    recovered = _projections(x, drums, rows, g, rate, offset, skip, layers)
    fitted = {p["slot"] for p in recovered}
    physical = [p for p in physical if p["slot"] not in fitted]
    found = direct+physical+recovered
    found += original_rises(x, drums, g, rows, raw, rate, offset, {p['slot'] for p in found})
    found = pulse_layer.refine(x, drums, g, rate, offset, rows, raw, layers, use_layer, found)
    # A short movement can already disagree with a well measured onset.
    # Inspect the isolated signal too when the fast pass skipped its fit.
    conflict = np.zeros(len(rows), dtype=bool)
    for p in found:
        i = p["slot"]
        if (p["action"] == "refinement" and not use_layer[i]
                and rows[i]["reason"] == "multiband" and p.get("source_method") == "noise"):
            conflict[i] = True
    if np.any(conflict):
        extra = source_fronts(drums, g, rate, mask=conflict)
        layers = [extra[i] if conflict[i] else layer for i, layer in enumerate(layers)]
    found = [p for p in found if not pulse_conflict.keep_prior(
        rows[p["slot"]], p, raw[p["slot"]], layers[p["slot"]], drums, rate, offset)]
    found = pulse_side.refine(x, drums, g, rate, offset, rows, raw, found)
    found = pulse_corners.refine(x, drums, g, rate, offset, rows, found)
    found = pulse_corners.refine_short(x, drums, g, rate, offset, rows, raw, found)
    found = pulse_bass_rise.refine(x, drums, g, rate, offset, rows, raw, found)
    found = pulse_noise_rise.refine(x, drums, g, rate, offset, rows, raw, found)
    found += pulse_doublet.additional(x, drums, g, rate, offset, rows, raw, found)
    return sorted(found, key=lambda p: p["slot"])


def merge_observations(rows, proofs, rate):
    """Do not count different instruments in a cell as agreement or extra votes."""
    direct = [p for p in proofs if "validation" not in p]
    out = _integrate(rows, direct, rate)
    for p in proofs:
        i, t = p["slot"], p["frame"]
        row = rows[i]
        special = _coarse(row)
        native = p.get("timing_reference") == "original"
        exception = (special and (special == p["action"] or (native and special == "threshold"))
                     or native and p["action"] == "source_rise" and movable_rise(row)
                     or p["action"] == "isolated_rise" and pulse_layer.possible(row)
                     or native and p["action"] == "noise_variance" and pulse_noise_rise._disputed(row, rate))
        if p["prior_frame"] != row.get("frame"):
            continue
        if p["action"] == "additional":
            if _others(row):
                old = out[i].get("secondary_onsets", [])
                if not any(abs(t-q["frame"])*1.e6 <= 250*rate for q in old):
                    out[i] = dict(out[i], secondary_onsets=old+[p])
            continue
        if _protected(row) and not exception:
            continue
        if "validation" not in p:
            continue
        if any((t-out[j]["frame"])*(i-j) < .026*rate for j in (i-1, i+1)
               if 0 <= j < len(out) and out[j].get("frame") is not None):
            continue
        event = dict(method="original_stereo" if native else "projected_stereo",
                     offset=t-int(row["guide"]), raw_agreement=True, proof=p)
        if row.get("event"):
            event.update(prior_frame=row["frame"], prior=row["event"])
        out[i] = dict(row, frame=t, reason=event["method"], event=event)
    return out


def reconcile(source, drums, rows, rate, *, drum_start=0, full=True, source_review=None):
    """Final independent stereo check, including non-primary subdivisions."""
    proofs = corroborated_edges(source, drums, rows, rate, drum_start=drum_start,
                                full=full, source_review=source_review)
    return merge_observations(rows, proofs, rate)
