"""Cross-check a low attack hidden by a different stereo instrument.

Use observations of the recording before the attack to predict the portion
shared with the orthogonal channel. Estimate time in the unaltered recording
and the drum view separately. This analysis never writes audio or uses a
nominal beat time to generate an event.
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt

from .pulse_delay import aligned
from .pulse_joint import _guard
from .pulse_spectral import _axis_fit, _carrier, _report, _starting_point


def _separate(audio, at, rate, size, past, lag, damping, order):
    """Regress against the side channel, including short inter-channel lags."""
    n = round(lag*rate)
    grid = np.arange(-round(past*rate), round((size+.001)*rate))
    z = audio[at+grid].astype(float)
    smooth = sosfiltfilt(butter(3, 360, fs=rate, output="sos"), z, axis=0)
    body = smooth[(grid >= 0) & (grid < .014*rate)]
    rest = smooth[(grid < -.004*rate) & (grid >= -.011*rate)]
    cov = body.T@body/len(body)-rest.T@rest/len(rest)
    if order:
        gap = max(1, round(.00042*rate))
        for _ in range(order):
            body = body[gap:]-body[:-gap]
        cov = body.T@body
    _, axes = np.linalg.eigh(cov)
    foreground = z@axes[:, 1]
    other = z@axes[:, 0]
    # The cut keeps all prediction taps in the observed recording.
    history = np.lib.stride_tricks.sliding_window_view(other, 2*n+1)
    g = grid[n:len(grid)-n]
    prior = g < -rate*.0038
    foreground = foreground[n:len(grid)-n]
    train = history[prior]
    gram = train.T@train
    gram.flat[::len(gram)+1] += max(1.e-10, damping*np.trace(gram)/len(gram))
    try:
        beta = np.linalg.solve(gram, train.T@foreground[prior])
    except np.linalg.LinAlgError:
        return
    est = foreground-history@beta
    floor = np.sqrt(np.mean(est[prior]**2))
    peak = np.sqrt(np.mean(est[(g >= 0) & (g < .012*rate)]**2))
    if peak < max(.0001, 3.*floor):
        return
    selected = (g >= -.005*rate) & (g < size*rate)
    return g[selected]*(1000./rate), est[selected]/peak, float(floor/peak)


def _fit(audio, at, rate, config):
    pitch = _separate(audio, at, rate, *config)
    if pitch is None:
        return
    times, samples, noise = pitch
    seed = _starting_point(times, samples, 120.)
    if not seed or seed[0] > .65:
        return
    first = _axis_fit(times, samples, *seed[1:])
    fit = _axis_fit(times, samples, first.x, seed[2], .985)
    error = np.sqrt(np.mean((samples-_carrier(times, fit.x, 1., False))**2))
    observation = _report(first, fit, at, rate, error)
    if observation:
        observation.update(frequency=float(fit.x[2]*1000/(2*np.pi)), noise=noise)
        return observation


# Different durations, channel directions and delay responses. The estimates
# share a source and never count as separate votes in context_consensus.
_VIEWS = ((.018, .025, .00062, .003, 0), (.012, .016, .00021, .03, 0),
          (.024, .035, .00060, .003, 1))


def _detect(audio, at, rate, index):
    margin = round(rate*.036)
    for _ in range(3):
        if not margin <= at < len(audio)-margin:
            return
        result = _fit(audio, at, rate, _VIEWS[index])
        if not result:
            return
        delta = abs(result["frame"]-at)
        if delta*1.e6 <= rate*100:
            break
        at = result["frame"]
    if (delta*1.e6 <= 250*rate and result["residual"] <= .26
            and 50 <= result["frequency"] <= 260 and result["rise_ms"] < 4.
            and abs(result["frame"]-result["first"]) < rate*.0005):
        return result


def _trials(audio, centre, rate, *, layer=False):
    found = []
    for i, dt in enumerate((0., -.001, .001)):
        detail = _detect(audio, centre+round(rate*dt), rate, i)
        if not detail:
            return
        found.append(detail)
        stamps = [p["frame"] for p in found]
        hz = [p["frequency"] for p in found]
        if (max(stamps)-min(stamps))*1.e6 > (750 if layer else 250)*rate or max(hz) > 1.24*min(hz):
            return
    return found


def _paired(x, y, centre, rate):
    left = _trials(x, centre, rate)
    if not left:
        return
    t = sorted(p["frame"] for p in left)[1]
    right = _trials(y, t, rate, layer=True)
    if not right:
        return
    hz = [p["frequency"] for p in left+right]
    if max(hz) > min(hz)*1.3:
        return
    # Separation may soften the transient or a pre-echo may precede
    # a ramp. Check the end of the ramp when the starts disagree.
    u = sorted(p["frame"] for p in right)[1]
    segment = [p["frame"] for p in right]
    if abs(t-u)*1.e6 > 250*rate or (max(segment)-min(segment))*1.e6 > 250*rate:
        if min(segment) < t-rate*.00075 or max(segment) > t+.000125*rate:
            return
        bounds = [p["frame"]+p["rise_ms"]*rate*.001 for p in left+right]
        if max(bounds)-min(bounds) > .00025*rate:
            return
    waveform = _guard(x, y, t, rate)
    if not waveform:
        return
    proof = dict(method="stereo_side", matches=waveform, original=left, layer=right)
    if (aligned(x, y, t, rate, proof, require=True)
            and abs(proof["broadband_delay"]["lag"])*1.e6 <= 50*rate):
        return t, proof


def _proposal(checked, slot, prior, offset, rate, action):
    t, proof = checked
    evidence = dict(proof)
    for name in ("original", "layer"):
        evidence[name] = [dict(p, frame=p["frame"]+offset, first=p["first"]+offset)
                          for p in proof[name]]
    trials = [p["frame"] for p in evidence["original"]]
    return dict(slot=slot, frame=t+offset, action=action, prior_frame=prior,
                source_method="stereo_side", drum_method="stereo_side",
                timing_reference="original", validation=evidence, trials=trials,
                spread_us=round((max(trials)-min(trials))*1.e6/rate, 3))


def _contained(t, slot, g, rows, offset, rate, proposed):
    for j in (slot-1, slot+1):
        if not 0 <= j < len(g):
            continue
        if abs(t-g[slot])*2 >= abs(g[j]-g[slot]):
            return False
        times = [rows[j].get("frame")]
        times.extend(p["frame"] for p in proposed.get(j, ()))
        if any((t+offset-u)*(slot-j) < .026*rate for u in times if u is not None):
            return False
    return True


def refine(x, y, g, rate, offset, rows, raw, proposals):
    """Check unresolved competing instruments without making a second vote."""
    index = {}
    for p in proposals:
        index.setdefault(p["slot"], []).append(p)
    out = list(proposals)
    for i, row in enumerate(rows):
        origin = row.get("frame")
        source = raw[i].get("frame")
        event = row.get("event") or {}
        if origin is None or source is None or not event or row.get("bass_body"):
            continue
        if any(row.get(k) or event.get(k)
               for k in ("locked", "manual", "clipped", "close_pair", "chirp_fit")):
            continue
        spectrum = raw[i].get("reason") == "spectrum"
        previous = index.get(i, [])
        changed = [p for p in previous if p["action"] != "additional"]
        if changed:
            # A broad multiband estimate has already been replaced with
            # a tonal edge. Only refine the latter inside the same attack.
            p = changed[0]
            if (len(previous) != 1 or not spectrum or row.get("reason") != "multiband"
                    or p["action"] != "refinement" or p["frame"] != source+offset
                    or p.get("source_method") != "spectrum"
                    or p.get("timing_reference") != "original"):
                continue
            result = _paired(x, y, source, rate)
            if not result:
                continue
            t, check = result
            if (not 250*rate < abs(t-source)*1.e6 <= 1000*rate
                    or max(v["noise"] for v in check["original"]+check["layer"]) > .05
                    or not _contained(t, i, g, rows, offset, rate, index)):
                continue
            better = _proposal(result, i, origin, offset, rate, "refinement")
            better["superseded"] = p
            out[out.index(p)] = better
            index[i] = [better]
            continue
        if abs(source+offset-origin) <= .003*rate:
            continue
        # The hit on the other instrument remains an alternative. Do not
        # merge it into the first sound or add a near-duplicate timestamp.
        known = [origin-offset]+[p["frame"]-offset for p in previous+row.get("secondary_onsets", [])]
        seeds = [origin-offset]
        if spectrum and all(abs(source-t) > rate*.003 for t in known):
            seeds.append(source)
        for centre in seeds:
            result = _paired(x, y, centre, rate)
            if not result:
                continue
            t, check = result
            if (abs(t-centre) > .005*rate or min(abs(t-u) for u in known) <= .003*rate
                    or not _contained(t, i, g, rows, offset, rate, index)):
                continue
            extra = _proposal(result, i, origin, offset, rate, "additional")
            out.append(extra)
            index.setdefault(i, []).append(extra)
            break
    return out
