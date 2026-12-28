"""An independent source-only clock for inspecting ambiguous attacks.

Only PCM before/after a candidate informs its time. No synthesis, stem,
nearest-grid fallback, meter preference, or temporal snap. A proposal is
not evidence of an isolated drum. Keep it separate from playback anchors.
"""

from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .pulse_foreground import _change, _innovation
from .pulse_spectral import difference_fit, stereo_fit
from .review_percussion import _check_inputs


_fits = ContextVar("local_onset_fits", default=None)


@contextmanager
def local_fits():
    """Share identical local fits only within one short multi-pass search.

    The centre selection, thresholds and waveform tests always run anew.
    Different origins can select the same physical interval. Fitting the
    identical samples again provides no additional evidence.
    """
    token = _fits.set({})
    try:
        yield
    finally:
        _fits.reset(token)


def _fit(fn, x, at, rate, *args):
    memo = _fits.get()
    if memo is None:
        return fn(x, at, rate, *args)
    left, right = at-round(.055*rate), at+round(.015*rate)
    if left < 0 or right > len(x):
        return fn(x, at, rate, *args)
    # Both fitters see at most these real stereo samples, including the
    # whole covariance interval. Include the carrier seed and sample rate.
    # Limit the retained footprint even for a long, high-rate timeline.
    window = x[left:right]
    if window.nbytes > 131072:
        return fn(x, at, rate, *args)
    key = (fn, rate, args, window.dtype.str, window.shape, window.tobytes())
    if key not in memo:
        if len(memo) >= 128:
            memo.clear()
        hit = fn(x, at, rate, *args)
        memo[key] = None if hit is None else dict(
            hit, frame=hit["frame"]-int(at), first=hit["first"]-int(at))
        return hit
    hit = memo[key]
    if hit is not None:
        return dict(hit, frame=hit["frame"]+int(at), first=hit["first"]+int(at))


def _moments(pair):
    x, y = pair.T
    z = np.stack((x*x, y*y, x*y), axis=1)
    return np.vstack((np.zeros((1, 3)), np.cumsum(z, axis=0)))


def _ratio(past, fresh, floor):
    # Largest generalized eigenvalue. No channel sum that could cancel
    # a phase-inverted stroke. A small ridge protects a mono projection.
    a, b, c = past.T
    d, e, f = fresh.T
    a, b = a+floor, b+floor
    det = np.maximum(a*b-c*c, floor**2)
    trace = (a*e+b*d-2*c*f)/det
    disc = trace*trace-4*(d*e-f*f)/det
    return np.maximum(0., .5*(trace+np.sqrt(np.maximum(0., disc))))


def _contrasts(x, points, rate, filt):
    raw = x.astype(float, copy=False)
    delta = np.diff(raw, axis=0, prepend=raw[:1])*(rate/48000)
    low = sosfiltfilt(filt, raw, axis=0)
    for z, before, width, gain, floor, band in (
            (raw, .006, .0025, 1., 2.e-6, "level"),
            (delta, .006, .003, 1.1, 4.e-7, "slope"),
            (low, .009, .005, .35, 3.e-6, "bass")):
        m = _moments(z)
        a, b = round(rate*before), round(rate*width)
        prior = (m[points]-m[points-a])/a
        fresh = (m[points+b]-m[points])/b
        power = fresh[:, :2].sum(axis=1)
        ratio = _ratio(prior, fresh, floor)
        scores = gain*ratio**.55*np.maximum(power, 0.)**.45
        scores[(ratio < 3.5) | (power <= 1.5e-5)] = 0.
        yield band, scores


def _rank(x, at, left, right, rate, filt, *, every_sample=False):
    step = 1 if every_sample else max(1, round(.00025*rate))
    points = at+np.arange(-(left//step), right//step+1)*step
    out = []
    for band, scores in _contrasts(x, points, rate, filt):
        i = int(scores.argmax())
        if scores[i] > 0.:
            out.append((float(scores[i]), int(points[i]), band))
    return sorted(out, reverse=True)


def _sharpness(x, pts, rate):
    a, b = round(.004*rate), round(.00022*rate)
    delta = np.diff(x, axis=0, prepend=x[:1]).astype(float)
    for z in (delta, np.diff(delta, axis=0, prepend=delta[:1])):
        m = _moments(z)
        cov = (m[pts-b]-m[pts-a]+m[pts+a]-m[pts+b])/(2*(a-b))
        d, e, f = cov.T
        d, e = d+2.e-8, e+2.e-8
        u, v = z[pts].T
        score = (e*u*u+d*v*v-2*f*u*v)/np.maximum(d*e-f*f, 4.e-16)
        yield score


def _spur(x, lo, hi, rate):
    """Retry isolated sharp attacks with poor envelope contrast."""
    pts = np.arange(lo, hi+1)
    best = None
    for score in _sharpness(x, pts, rate):
        i = int(score.argmax())
        if score[i] > 25. and (best is None or score[i] > best[0]):
            best = float(score[i]), int(pts[i])
    return best and best[1]


def _whiten(samples, before, floor):
    cov = before.T@before/len(before)
    eig, axes = np.linalg.eigh(cov)
    return samples@(axes/np.sqrt(np.maximum(eig, max(floor, 1.e-4*eig[-1]))))


def _variance_change(z, h, rate):
    white = _whiten(z, z[:h-round(.0015*rate)], 1.e-10)
    body = white[h:h+round(rate*.002)]
    power, axes = np.linalg.eigh(body.T@body)
    tone = white@axes[:, -1]
    result = _change(tone, h, rate)
    return float(power[-1]/len(body)), None if result is None else int(result-h)


def _envelope(x, at, rate):
    h = round(.010*rate)
    raw = x[at-h-1:at+round(.006*rate)].astype(float)
    first, second = (_variance_change(z, h, rate) for z in (raw[1:], np.diff(raw, axis=0)))
    return max(first[0], second[0]), first[0] > 2.*second[0], first[1], second[1]


def _prediction(x, at, rate, envelope):
    level = envelope[1]
    offsets = [envelope[2 if level else 3]]
    for span in (.018, .030):
        z = _innovation(x, at, rate, span)
        if not level:
            z = np.diff(z, axis=0, prepend=z[:1])
        offsets.append(_variance_change(z, round(.004*rate), rate)[1])
    votes = [v for v in offsets if v is not None]
    if len(votes) >= 2:
        return at+round(np.median(votes))
    return at+offsets[0] if offsets[0] is not None else None


def _step(x, at, rate):
    h = round(rate*.010)
    raw = x[at-h-1:at+round(.008*rate)].astype(float)
    slope = np.diff(raw, axis=0)
    z = _whiten(slope, slope[:h-round(.002*rate)], 1.e-9)
    q = h+np.arange(-round(.002*rate), round(.0025*rate))
    v = np.sum(z*z, axis=1)
    peak = int(q[np.argmax(v[q])])
    signal = np.sqrt(v[peak])
    low, nt = round(rate*.00025), round(rate*.003)
    bg = np.sqrt(max(1.e-8, np.mean(v[peak-nt:peak-low]), np.mean(v[peak+low:peak+nt])))
    rival = max(np.max(v[q[abs(q-peak) > low]]), 1.e-9)**.5
    if signal < max(8., 6.*bg, 2.*rival):
        return None
    k = peak
    while k > q[0] and v[k-1] >= max(.006*v[peak], 25.):
        k -= 1
    return int(k+at-h)


def _residual(x, at, rate):
    # A two-channel linear predictor trained strictly before the region.
    # This can expose a step underneath a much louder ringing instrument.
    lag = max(4, round(rate*.00021))
    ticks = np.arange(-round(rate*.018), round(rate*.008))+at
    pre = ticks < at-round(rate*.0038)
    z = x[ticks].astype(float)
    past = x[ticks[0]-lag:ticks[-1]].astype(float)
    hist = np.lib.stride_tricks.sliding_window_view(past, lag, axis=0).reshape(len(ticks), -1)
    gram = hist[pre].T@hist[pre]
    gram.flat[::len(gram)+1] += max(1.e-10, np.trace(gram)/len(gram)*1.e-5)
    err = z-hist@np.linalg.solve(gram, hist[pre].T@z[pre])
    return _whiten(err, err[pre], 1.e-10), int(at-ticks[0])


def _shock(err, h, at, rate):
    left = h-round(.0038*rate)
    e = np.linalg.norm(err, axis=1)
    k = int(np.argmax(e[left:h+round(.0028*rate)]))+left
    dist, span = round(.00033*rate), round(.002*rate)
    other = np.r_[e[k-span:k-dist], e[k+dist:k+span]]
    limit = max(4.5, .018*e[k])
    onset = None
    if e[k] > limit:
        indices = np.flatnonzero(e[left:k+1] >= limit)+left
        start = k
        for i in indices[-2::-1]:
            if start-i > round(.00016*rate):
                break
            start = i
        onset = int(start+at-h)
    isolated = e[k] >= max(7., 4.*np.mean(other**2)**.5, 1.8*np.max(other))
    return onset, float(e[k]), bool(isolated)


def _variance(err, h, at, rate):
    body = err[h:h+round(rate*.002)]
    power, axes = np.linalg.eigh(body.T@body/len(body))
    strain = err@axes[:, -1]
    near = strain[h:h+round(rate*.002)]
    votes = []
    if power[-1] >= 85 and np.mean(near[:-1]*near[1:] < 0) > .3:
        for i in range(-2, 3):
            pos = _change(strain, h+round(i*.00041*rate), rate)
            if pos is not None:
                votes.append(int(pos+at-h))
    return float(power[-1]), votes


def _combine(x, at, low, rate, hz, stereo, delta, envelope):
    # For well-conditioned two-channel fits the second optimizer is a
    # diagnostic only. At low frequencies the ramp and initial phase can
    # trade places. Let the independent change points constrain that fit.
    frame = stereo["frame"]
    se = stereo["sensitivity_us"]
    if delta is None or se <= 20.:
        return frame
    diff = delta["frame"]
    if hz > 260:
        if (stereo["rise_ms"] > 1. and stereo["residual"] < .2 and
                abs(stereo["first"]-frame)*1.e6 > 166*rate and
                abs(stereo["first"]-diff)*1.e6 < 125*rate):
            return round((frame+diff)/2)
        return frame
    middle = _prediction(x, at, rate, envelope)
    if middle is None:
        return frame
    pool = [frame, diff, middle, at, low]
    if abs(low-at) >= .001*rate and abs(low-at) > abs(frame-diff)*2:
        pool = [frame, diff]
    if se < 65 and abs(diff-middle) > .00025*rate:
        pool.extend([frame]*4)
    if se > 80 and abs(at-low) <= .001*rate:
        pool.extend([at, low])
    result = round(np.median(pool))
    # With high model residual the stereo envelope may extrapolate into
    # the previous note. Limit this correction to the same local rise.
    if stereo["residual"] > .74 and .00025*rate < diff-result < .001*rate:
        result = round((result+diff)/2)
    return result


def _tone(x, at, ranked, rate, envelope, full):
    body = x[at:at+round(.015*rate)].astype(float)
    spec = (abs(np.fft.rfft(body, n=rate//10, axis=0))**2).sum(axis=1)
    peak = int(np.argmax(spec))
    hz = peak*10
    purity = spec[max(0, peak-12):peak+12].sum()/max(spec.sum(), 1.e-10)
    detail = dict(peak_hz=hz, concentration=float(purity))
    if full and purity >= .28:
        diff = _fit(difference_fit, x, at, rate, hz)
        if diff:
            detail["difference"] = diff
        if purity > .29 and hz < 2400:
            alt = next((p for _, p, s in ranked if s == "bass"), at)
            low = alt if hz < 265 and abs(alt-at) < .004*rate else at
            stereo = _fit(stereo_fit, x, low, rate)
            if stereo and stereo["residual"] < .97 and stereo["initial_error"] < .89:
                detail["stereo"] = stereo
                return _combine(x, at, low, rate, hz, stereo, diff, envelope), "spectrum", detail
        if diff and diff["sensitivity_us"] < 160. and diff["initial_error"] < .36:
            return diff["frame"], "difference", detail
    if envelope[0] < 5.:
        return None
    estimated = _prediction(x, at, rate, envelope)
    if estimated is not None:
        return estimated, "variance", detail


def _single(x, centre, left, right, rate, filt, full, *, every_sample=False):
    ranked = _rank(x, centre, left, right, rate, filt, every_sample=every_sample)
    if ranked:
        score, at, band = ranked[0]
        envelope = _envelope(x, at, rate)
        err, h = _residual(x, at, rate)
        level, votes = _variance(err, h, at, rate)
        if envelope[0] >= 5. or level >= 7.:
            detail = dict(band=band, contrast=score, level=envelope[0], innovation=level)
            step = _step(x, at, rate)
            if step is not None:
                return step, "step", detail
            onset, power, isolated = _shock(err, h, at, rate)
            if onset is not None and isolated:
                return onset, "impulse", detail
            if len(votes) >= 2:
                frame = int(np.median(votes))
                if onset is not None and power >= 60. and 0 < onset-frame < .00075*rate:
                    frame = round(.5*(onset+frame))
                return frame, "noise", dict(detail, origins=len(votes))
            result = _tone(x, at, ranked, rate, envelope, full)
            if result is not None:
                frame, reason, info = result
                return frame, reason, dict(detail, **info)
    sharp = _spur(x, centre-left, centre+right, rate)
    if sharp is None:
        return None
    onset, power, isolated = _shock(*_residual(x, sharp, rate), sharp, rate)
    if onset is not None and isolated:
        return onset, "isolated_step", dict(band="slope", peak=power)


def source_fronts(source, guides, rate, *, mask=None, full=True, every_sample=False):
    """Report source attack hypotheses, never confirmed kick markers.

    A row is returned for every position, including missing context and
    intentionally unmeasured cells. This preserves numbering in 3/4, 4/4
    and incomplete bars. Stereo buffers are bounded by the local span.
    Use every_sample to avoid quantizing the search for seeds.
    """
    if type(every_sample) is not bool:
        raise ValueError("Invalid sample search flag")
    g = _check_inputs(source, guides, rate, fast=True)
    enabled = np.ones(len(g), dtype=bool) if mask is None else np.asarray(mask)
    if enabled.shape != g.shape or enabled.dtype.kind != "b":
        raise ValueError("Invalid source front mask")
    filt = butter(3, 570., fs=rate, output="sos")
    margin = round(.056*rate)
    reach = round(.065*rate)
    spans = np.diff(g)
    rows = []
    for i, guide in enumerate(g):
        row = dict(slot=i, guide=int(guide), frame=None, reason="unmeasured")
        rows.append(row)
        if not enabled[i]:
            continue
        radius = min(reach, (int(min(spans[max(0, i-1):i+1]))-1)//2)
        left = min(radius, int(guide)-margin)
        right = min(radius, len(source)-int(guide)-margin-1)
        if min(left, right) < 0:
            row["reason"] = "insufficient_context"
            continue
        start = int(guide)-left-margin
        end = int(guide)+right+margin+1
        try:
            obs = _single(source[start:end], int(guide)-start, left, right, rate, filt, full,
                          every_sample=every_sample)
        except np.linalg.LinAlgError:
            row["reason"] = "ill_conditioned"
            continue
        if obs is None:
            row["reason"] = "no_contrast"
            continue
        frame, method, proof = obs
        stamp = int(frame+start)
        if not guide-left <= stamp <= guide+right:
            row["reason"] = "outside_cell"
            continue
        for key in ("difference", "stereo"):
            if key in proof:
                proof[key]["first"] += start
                proof[key]["frame"] += start
        row.update(frame=stamp, reason=method, offset_us=(stamp-int(guide))*1.e6/rate, evidence=proof)
    return rows


def compare_fronts(fronts, hits, origin, rate):
    """Compare local origin-relative source proposals with absolute drum times.

    Disagreement may mean a different instrument. No source-only proposal
    may change a playback anchor or the number of confirmed drum hits.
    """
    if (not isinstance(origin, (int, np.integer)) or not isinstance(rate, (int, np.integer))
            or not 16000 <= rate <= 192000 or not len(hits) or len(hits) % 4
            or len(fronts) != len(hits)):
        raise ValueError("Invalid source comparison geometry")
    origin = int(origin)
    cells = []
    summary = {k: [0]*4 for k in ("agrees", "nearby", "competing", "source_only",
                                   "drums_only", "neither")}
    for i, (proposal, hit) in enumerate(zip(fronts, hits)):
        guide = hit["guide"]
        if (hit["slot"] != i or proposal["slot"] != i
                or not isinstance(guide, (int, np.integer))
                or not isinstance(proposal["guide"], (int, np.integer))
                or proposal["guide"]+origin != guide
                or (i and guide-hits[i-1]["guide"] < .060*rate)):
            raise ValueError("Different subdivision clocks")
        raw, drum = proposal.get("frame"), hit.get("frame")
        if hit.get("clipped"):
            drum = None
        span = min(abs(guide-hits[j]["guide"]) for j in (i-1, i+1) if 0 <= j < len(hits))
        for frame, start in ((raw, origin), (drum, 0)):
            if frame is not None and (not isinstance(frame, (int, np.integer))
                    or int(frame) < 0 or 2*abs(int(frame)+start-int(guide)) >= span):
                raise ValueError("Candidate outside source cell")
        offset = None
        stamp = None if raw is None else int(raw)+origin
        if drum is None:
            status = "neither" if stamp is None else "source_only"
        elif stamp is None:
            status = "drums_only"
        else:
            offset = (stamp-int(drum))*1.e6/rate
            status = "agrees" if abs(offset) <= 250 else "nearby" if abs(offset) <= 3000 else "competing"
        summary[status][i%4] += 1
        cells.append(dict(slot=i, guide=int(guide), source_frame=stamp, drum_frame=drum,
                          method=proposal["reason"], delta_us=offset, status=status))
    return dict(cells=cells, per_division=summary, origin=origin,
                scope="Independent stereo onsets only. Different instruments may overlap. "
                      "Neither approval nor a change to drum timing.")
