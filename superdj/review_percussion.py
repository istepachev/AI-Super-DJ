"""Evidence for previously unresolved percussive events in stereo review decks.

Time maps only locate the search regions. Never synthesize an onset from a clock.
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt, find_peaks
from functools import lru_cache

from .source_deck_fronts import _match


@lru_cache(maxsize=32)
def _filters(rate):
    bands = [(180, 900), (780, 2800), (2500, 6800), (6100, 16000)]
    return [butter(3, (lo, min(hi, rate*.45)), fs=rate, output="sos",
                   btype="bandpass") for lo, hi in bands]


def _views(audio, rate):
    parts = [sosfiltfilt(sos, audio, axis=0) for sos in _filters(rate)]
    return np.stack(parts, axis=1)


def _ranked_peaks(scores, distance):
    """Retain the earlier crest for equal peaks, including saturated plateaus.

    SciPy's distance filter can choose either equally strong neighbour
    depending on the underlying sort. Work with the original plateau centres
    and make priority explicit before measuring the precise leading edge.
    """
    peaks = find_peaks(scores)[0]
    blocked = np.zeros(len(scores), dtype=bool)
    for k in peaks[np.argsort(-scores[peaks], kind="stable")]:
        if not blocked[k]:
            blocked[max(0, k-distance+1):k+distance] = True
            yield k


def _direct_energy(bands, rate, search):
    """Measure signed growth in multiple independent bands and time scales."""
    ms = rate / 1000
    power = np.mean(bands**2, axis=-1)
    cs = np.vstack((np.zeros((1, 4)), np.cumsum(power, axis=0)))
    mid = len(bands)//2
    pos = np.arange(mid-search, mid+search+1, max(1, round(ms/10)))
    windows = []
    for scale in (3, 7, 12):
        w = round(ms*scale)
        before = (cs[pos]-cs[pos-2*w])/(2*w)
        after = (cs[pos+w]-cs[pos])/w
        floor = np.maximum(1.e-10, after.max(axis=0)*.002)
        gain = 10*np.log10((after+floor)/(before+floor))
        windows.append((gain, after, before))
    def median3(a, b, c):
        return np.maximum(np.minimum(a, b), np.minimum(np.maximum(a, b), c))

    growth = median3(*(w[0] for w in windows))
    levels = median3(*(w[1] for w in windows))
    db = 10*np.log10(np.maximum(1.e-14, levels))
    weights = np.clip((db+70)/17, 0, 1)
    bright = np.maximum(0, np.minimum(18, growth-2))*weights
    scores = bright.sum(axis=1) - .5*bright.max(axis=1)
    peaks = _ranked_peaks(scores, round(2*ms/(pos[1]-pos[0])))
    events = []
    for i in peaks:
        at = pos[i]
        support = (growth[i] >= 4.) & (db[i] >= -63)
        if np.count_nonzero(support) < 2:
            continue
        largest = float(growth[i, support].max())
        # Resolve a single point within the rising sound, separately from
        # the centre of the energy detector.
        weight = np.where(support, bright[i], 0.)
        span = np.arange(at-round(1.6*ms), at+round(2.4*ms)+1)
        left = (cs[at]-cs[at-round(5*ms)])/round(5*ms)
        right = (cs[at+round(4*ms)]-cs[at])/round(4*ms)
        left = np.maximum(left, 1.e-12)
        right = np.maximum(right, 1.e-12)
        step = (right-left)/np.maximum(1.e-6, np.log(right/left))
        step = np.where(right > left*1.05, step, (left+right)*.5)
        offsets = np.argmin(cs[span] - (span-at)[:,None]*step, axis=0)
        centers = span[offsets]
        order = np.argsort(centers)
        median = order[np.searchsorted(np.cumsum(weight[order]), .5*sum(weight))]
        time = int(centers[median])
        if abs(time-mid) >= search or any(abs(time-mid-r["offset"]) < 2*ms for r in events):
            continue
        events.append(dict(offset=time-mid, strength=float(scores[i]), rise_db=largest,
                           bands=int(support.sum()), spread_ms=float(np.ptp(centers[support])/ms),
                           level_db=float(np.max(db[i,support])), dominant=int(np.argmax(weight))))
    return events


def _recurrence_view(z, q, rate, limit=.062):
    radius = round(limit*rate)
    patches = np.array([z[at-radius:at+radius] for at in q], dtype=np.float64).mean(axis=2)
    return np.stack([sosfiltfilt(butter(3, fs=rate, Wn=f, btype="bandpass", output="sos"),
                                 patches, axis=1)
                     for f in ((105, 520), (460, 2100), (1700, 5450))], axis=2)


def _normalised_bars(view, rate):
    m, ms = view.shape[1]//2, rate/1000
    rows = view[:, m-round(15*ms):m+round(18*ms)]
    level = np.sqrt(np.mean(rows**2, axis=1, keepdims=True)).clip(1.e-6)
    return view/level


def _held_out_profiles(views, bars, rate):
    """Leave the measured bar out of every median, including partial bars.

    Deleting m rows advances a median rank by at most m places. Select
    that short central range once. In each bin, removing a row at or
    below the candidate advances the rank by one. Once a larger row is
    reached the remaining (sorted) rows can no longer affect that rank.
    Tied values are interchangeable. No peer contributes to its own test.
    """
    ids, counts = np.unique(bars, return_counts=True)
    n = len(views)
    m = int(max(counts, default=0))
    if n < 24 or m > 4:
        for bar, size in zip(ids, counts):
            if n-size >= 12:
                peers = bars != bar
                yield peers, _reference(views[peers], rate)
        return
    work = _normalised_bars(views, rate)
    lo = (n-m-1)//2
    hi = (n+m)//2
    mid = np.partition(work, np.arange(lo, hi+1), axis=0)[lo:hi+1].copy()
    for bar, size in zip(ids, counts):
        peers = bars != bar
        held = np.sort(work[~peers], axis=0)

        def pick(rank):
            base = rank-lo
            value = mid[base]
            active = True
            for k, v in enumerate(held):
                active = active & (v <= value)
                value = np.where(active, mid[base+k+1], value)
            return value

        total = n-int(size)
        estimate = pick((total-1)//2)
        if total % 2 == 0:
            estimate = (estimate + pick(total//2))*.5
        yield peers, _transient(estimate, rate)


def _reference(view, rate):
    """Separate the common short transient from a bed that differs across bars."""
    return _transient(np.median(_normalised_bars(view, rate), axis=0), rate)


def _transient(profile, rate):
    m, ms = len(profile)//2, rate/1000
    # The reference has no timing authority unless the actual sound rises.
    patch = profile[m-round(ms*22):m+round(ms*22)]
    power = np.mean(patch[:, 1:]**2, axis=1)
    cs = np.r_[0., np.cumsum(power)]
    pos = np.arange(round(ms*5),len(patch)-round(ms*6))
    steps = []
    for duration in (.9, 1.7, 3.):
        w = round(ms*duration)
        check = pos[pos >= 2*w]
        peak = (cs[check+w]-cs[check])/w
        past = (cs[check]-cs[check-2*w])/(2*w)
        eps = max(peak.max()*.01, 1.e-10)
        score = (peak+eps)/(past+eps)
        peak_id = np.argmax(np.where(peak>eps*9,score,0))
        if score[peak_id]<6 or peak[peak_id]<=eps*9:
            continue
        at = check[peak_id]
        span = np.arange(at-w//2, at+w//2+1)
        level = (peak[peak_id]-past[peak_id])/np.log(score[peak_id])-eps
        front = span[np.argmin(cs[span]-span*level)]-len(patch)//2
        steps.append((front, 10*np.log10(score[peak_id])))
    if len(steps)<2:
        return None
    votes=max(([j for j in steps if abs(j[0]-s[0])<=.7*ms] for s in steps),key=len)
    if len(votes)<2:
        return None
    return int(round(np.median([a for a,_ in votes]))), profile, min(x[1] for x in votes)


def _trace(template, view, center, rate, reach):
    m,ms = len(view)//2, rate/1000
    start = m + center - round(1.0*ms)
    found=[]
    for length in (17.,24.):
        end = m + center + round(ms*length)
        ref = template[start:end]
        span = view[m-reach-round(ms):m+reach+round(ms*length)]
        # Use the same whitening in both signals. The two durations
        # must support a single lag on this beat.
        ref = ref/np.sqrt(np.maximum(1e-12,np.mean(ref**2,axis=0)))
        span = span/np.sqrt(np.maximum(1e-12,np.mean(span**2,axis=0)))
        pos, best, other = _match(span,ref,round(.001*rate))
        found.append((pos-reach,best,best-other))
    return found

def direct(patch, rate, radius):
    """Use the stereo onset, then seek a masked instrument in its own channel."""
    bands = _views(patch, rate)
    views = {"stereo": bands, "L": bands[:, :, :1], "R": bands[:, :, 1:],
             "mid": bands.mean(axis=-1, keepdims=True), "side": np.diff(bands, axis=-1)/2}
    events = []
    for channel, local in views.items():
        found = _direct_energy(local, rate, radius)
        events.extend(dict(hit, view=channel) for hit in found)
    return sorted(events, key=lambda r: r["strength"], reverse=True)


def _attack_evidence(template, view, center, at, rate):
    """Reject a matching tail with a masked, erased or stationary leading edge."""
    middle, width = len(view)//2, round(.006*rate)
    now = view[middle+at:middle+at+width]
    before = view[middle+at-width:middle+at]
    ref = template[middle+center:middle+center+width]
    power = np.mean(now**2, axis=0)
    gain = (power + 1e-10)/(np.mean(before**2, axis=0) + 1e-10)
    corr = np.mean(ref*now, axis=0)/np.sqrt(power*np.mean(ref**2, axis=0)+1e-15)
    active = power > 1e-6
    if (not np.any(active) or max(gain[active]) < np.sqrt(2)
            or max(corr[active]) < .5):
        return None
    return dict(local_rise_db=float(10*np.log10(max(gain[active]))),
                local_correlation=float(max(corr[active])))


def _repeated_events(source, centers, rate, views=None, *, beat_indices=None, beats_per_bar=4):
    """Hold out an entire bar. Learn the common onset only from the other bars."""
    views = _recurrence_view(source, centers, rate) if views is None else views
    if beat_indices is None:
        beat_indices = np.arange(len(centers))
    bars = np.asarray(beat_indices)//beats_per_bar
    if bars.shape != (len(centers),):
        raise ValueError("Inconsistent original beat indices")
    events = {}
    for peers, profile in _held_out_profiles(views, bars, rate):
        if profile is None:
            continue
        center, template, gain = profile
        for i in np.flatnonzero(~peers):
            hits = _trace(template,views[i],center,rate,round(.034*rate))
            (u,c1,d1),(v,c2,d2)=hits
            if (abs(u-v)>max(2,round(.00016*rate)) or min(c1,c2)<.45 or min(d1,d2)<.08
                    or max(abs(u),abs(v))>=.033*rate):
                continue
            at = int(round((u+v)*.5))
            edge = _attack_evidence(template, views[i], center, at, rate)
            if edge is None:
                continue
            events[int(i)] = dict(method='recurrent',offset=at, **edge,
                                  peer_bars=len(set(bars[peers].tolist())),gain_db=float(gain),
                                  correlations=[c1,c2],margins=[d1,d2],lags=[int(u),int(v)])
    return events

def decisive(events,rate):
    for event in events:
        if (event["strength"]>=12 and event["bands"]>=3
                and event["rise_db"]>=7 and event["level_db"]>-50
                and sum(1 for e in events if abs(e["offset"]-event["offset"])<=.001*rate and
                        e["view"]!=event["view"] and e["strength"]>=6)>=1):
            return dict(event,method="multiband")

def _check_inputs(audio, ticks, rate, *, fast=False):
    positions = np.asarray(ticks)
    if (not isinstance(rate, (int, np.integer)) or not 16000 <= rate <= 192000 or
            audio.ndim != 2 or audio.shape[1] != 2 or audio.dtype.kind != 'f' or
            not np.isfinite(audio).all() or positions.dtype.kind not in 'iu' or
            positions.ndim != 1 or not len(positions) or len(positions)%4 or
            positions[0] < 0 or positions[-1] >= len(audio) or
            np.any(np.diff(positions.astype(np.int64)) < (.060 if fast else .090)*rate)):
        raise ValueError("Invalid stereo source or sixteenth-note clock")
    return positions.astype(np.int64)


def measure_native(audio, ticks, rate, *, beats_per_bar=4, fast=False, direct_mask=None):
    """Find onsets in uncut PCM. Supply 4 cells per beat, without the end.

    The expected times are only search centres. The measured frame can
    precede the proposed trim. An optional direct_mask limits work to
    individual observations. This mode never learns a recurring pattern from
    a selected subset. Repeated transients require an independently
    observed rise on other bars and two unique waveform matches here.
    """
    if beats_per_bar not in (3, 4) or not isinstance(beats_per_bar, (int, np.integer)):
        raise ValueError("Expected 3 or 4 quarters per bar")
    ticks = _check_inputs(audio, ticks, rate, fast=fast)
    radius = round(.100*rate)
    search = round(.035*rate)
    if fast:
        search = min(search, int(.42*min(np.diff(ticks))))
    result = [dict(slot=i, guide=int(t), event=None, reason="boundary")
              for i,t in enumerate(ticks)]
    interior = (ticks >= radius) & (ticks+radius <= len(audio))
    if direct_mask is not None:
        selected = np.asarray(direct_mask)
        if selected.shape != interior.shape or selected.dtype.kind != 'b':
            raise ValueError("A direct mask needs one boolean per slot")
        interior &= selected
        for i in np.flatnonzero(~selected):
            result[i]["reason"] = "not_examined"
    for phase in range(4) if direct_mask is None else ():
        selected = np.arange(phase, len(ticks), 4)
        # A cut at sample zero must not turn off the detector for all
        # the following beats. Keep the original bar numbers even when
        # the clipped beat is omitted from training and classification.
        selected = selected[interior[selected]]
        if len(selected) < 13:
            continue
        for j,r in _repeated_events(audio,ticks[selected],rate,beat_indices=selected//4, beats_per_bar=beats_per_bar).items():
            i = int(selected[j])
            if not fast or abs(r["offset"]) < search:
                result[i].update(event=r,reason="recurrent")
    for i in np.flatnonzero(interior):
        t=int(ticks[i])
        row=result[i]
        hits=direct(audio[t-radius:t+radius], rate, search)
        prior=row["event"]
        front=decisive(hits, rate)
        if prior is None:
            # A short wide-band click can be confined to the two upper
            # bands. Require agreement of both channels and a strong rise.
            if not front and hits:
                strong=[e for e in hits if e["strength"]>=18 and e["rise_db"]>=12]
                for e in strong:
                    if {q["view"] for q in strong if abs(q["offset"]-e["offset"])<=.0005*rate}>={"L","R"}:
                        front=dict(e,method="stereo_rise")
                        break
            if front:
                row.update(event=front, reason=front["method"])
            else:
                row["reason"]="weak" if hits else "no_joint_rise"
        elif front and ((abs(prior["offset"]-front["offset"])>.008*rate and
                         min(prior["correlations"])<.55 and front["strength"]>24)
                        or (.001*rate < prior["offset"]-front["offset"] < .008*rate
                            and front["strength"] > 24 and front["spread_ms"] < 1.5)):
            row.update(event=front,reason=front["method"])
        if row["event"] is not None:
            row["frame"]=t+row["event"]["offset"]
        row["candidates"]=hits[:3]
    return result
