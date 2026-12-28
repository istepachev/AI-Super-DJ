"""Cross-check a repeated bass pulse and its sharp high-frequency edge.

Use the original signed waveform. Learn the joint pattern from other bars
only. A positive result is a time for review, never a drum classification,
an edit to a cue, or a replacement for an unobserved beat.
"""
from numbers import Integral

import numpy as np
from scipy.signal import butter, correlate, sosfiltfilt

from .pulse_clicks import inspect_sharp
from .review_percussion import _check_inputs


def _norm(rows):
    return np.sqrt(np.sum(rows * rows, axis=1, keepdims=True))


def _unit(rows):
    return rows / np.maximum(_norm(rows), 1.e-12)


def _filtered(tape, rate, band, order=3):
    mode = "bandpass" if isinstance(band, tuple) else "highpass"
    coefficients = butter(order, band, btype=mode, fs=rate, output="sos")
    return sosfiltfilt(coefficients, tape, axis=1)


def _correlation(tape, kernel):
    """Signed cosine similarity at every valid lag and unscaled projection."""
    power = np.column_stack((np.zeros(len(tape)), np.cumsum(tape**2, axis=1)))
    energy = power[:, len(kernel):] - power[:, :-len(kernel)]
    dot = correlate(tape, kernel[None, :], mode="valid", method="fft")
    cosine = dot / np.maximum(1.e-14, np.sqrt(np.maximum(0., energy)) * np.linalg.norm(kernel))
    return np.clip(cosine, -1., 1.), dot


class _Detector:
    def __init__(self, rate):
        self.rate = rate
        self.window = round(.25 * rate)
        self.reach = round(.053 * rate)
        self.ms = rate / 1000
        self.scales = [(round(lo*self.ms), round(hi*self.ms)) for lo, hi in
                       [(-3, 120), (-2, 40), (-.15, .42), (-.25, 1.33), (-1, 7)]]

    def _features(self, audio):
        slope = np.diff(audio, axis=1, prepend=0.)
        return (_filtered(audio, self.rate, (32, 230)),
                _filtered(audio, self.rate, (110, 720)), slope, slope,
                _filtered(audio, self.rate, (950, 7000)))

    def train(self, patches, bars):
        """Pick one witness per bar from the most repeated bass pattern."""
        centre = self.window
        bank = [_unit(data[:, centre+lo:centre+hi])
                for data, (lo, hi) in zip(self._features(patches), self.scales)]
        bass = bank[0] @ bank[0].T
        body = bank[1] @ bank[1].T
        similar = (bass > .92) & (body > .60)
        cohorts = {}
        for i in range(len(bars)):
            ix = np.flatnonzero(similar[i])
            by_bar = {}
            for j in ix[np.argsort(-(bass[i, ix]+body[i, ix]), kind="stable")]:
                by_bar.setdefault(bars[j], j)
            if len(by_bar) >= 3:
                cohorts[i] = list(by_bar.values())
        if not cohorts:
            return None
        best = max(cohorts, key=lambda i: (len(cohorts[i]), similar[i].sum(),
                                            np.mean(body[i, cohorts[i]])))
        pick = cohorts[best]
        groups = [pick]
        if len(pick) >= 6:
            # Disjoint cohorts can disagree even with a convincing average.
            groups += [pick[::2], pick[1::2]]
        kernels = [[np.median(kn[group], axis=0) for kn in bank] for group in groups]
        return pick, kernels

    def _search(self, features, kernels, reach):
        rows = []
        mid = self.window
        for data, kernel, (lo, hi) in zip(features, kernels, self.scales):
            section = data[:, mid+lo-reach:mid+hi+reach]
            rows.append(_correlation(section, kernel)[0])
        score = np.stack(rows, axis=2) @ np.asarray([.35, .20, .18, .17, .10])
        index = np.argmax(score, axis=1)
        n = np.arange(len(score))
        value = score[n, index]
        distinct = abs(np.arange(score.shape[1]) - index[:, None]) > round(.65*self.ms)
        gap = value - np.max(np.where(distinct, score, -1.), axis=1)
        levels = np.column_stack([row[n, index] for row in rows])
        bass = np.argmax(rows[0], axis=1)
        strong = ((value >= .66) & (gap >= .10) & (levels[:, 0] >= .90) &
                  (levels[:, 1] >= .60) & (levels[:, 2] >= .60) &
                  (np.maximum(levels[:, 3], levels[:, 4]) >= .40) &
                  (abs(bass - index) * 1_000_000 <= self.rate * 250))
        return index - reach, value, gap, levels, strong

    def _verify_bands(self, witnesses, targets, offsets):
        """Measure low and high delays separately; check high energy against bass.

        Pure cosine similarity could accept a trace of high bleed after
        moving the tap. Its projection also has to be plausible relative
        to bass strength in the reference bars, on two different scales.
        """
        mid, reach = self.window, round(self.ms)
        tape = np.vstack((witnesses, targets))
        n = len(witnesses)
        index = np.arange(len(targets))[:, None]
        at = mid + offsets[:, None]
        bass = _filtered(tape, self.rate, (32, 230))
        length = round(100 * self.ms)
        ref_norm = _norm(bass[:n, mid:mid+length])
        amp = _norm(bass[n:][index, at+np.arange(length)]).ravel()
        low_lags, high_lags, high_cos = [], [], []
        wide_lags = []
        gains = [[], []]
        for band in ((55, 1300), 2100, 2500, 3400):
            signal = _filtered(tape, self.rate, band, order=5)
            low = isinstance(band, tuple)
            spans = ((-.83, 6.25), (-1, 15)) if low else ((-.15, .42), (-.31, 1.33))
            if band in (2100, 2500):
                # Look beyond the joint peak. A fraction of the displaced
                # tap can leak into the bass band and still match locally.
                start, stop = -round(.25*self.ms), round(2.92*self.ms)
                sweep = round(40*self.ms)
                reference = _unit(signal[:n, mid+start:mid+stop])
                broad = signal[n:][index, at+np.arange(start-sweep, stop+sweep)]
                _, projection = _correlation(broad, np.median(reference, axis=0))
                wide_lags.append(np.argmax(projection, axis=1)-sweep)
            for width, (lo, hi) in enumerate(spans):
                start, stop = round(lo*self.ms), round(hi*self.ms)
                rr = signal[:n, mid+start:mid+stop]
                ref = _unit(np.median(_unit(rr), axis=0, keepdims=True))[0]
                cut = signal[n:][index, at+np.arange(start-reach, stop+reach)]
                cosine, dot = _correlation(cut, ref)
                if low:
                    low_lags.append(np.argmax(cosine, axis=1)-reach)
                else:
                    if not width:
                        high_lags.append(np.argmax(dot, axis=1)-reach)
                        high_cos.append(cosine[:, reach])
                    model = np.median(_norm(rr) / np.maximum(ref_norm, 1.e-12))
                    gains[width].append(dot[:, reach] / np.maximum(amp * model, 1.e-12))
        return (np.column_stack(low_lags), np.column_stack(high_lags),
                np.mean(high_cos, axis=0), np.mean(gains, axis=1).T,
                np.column_stack(wide_lags))

    def bass_shapes(self, witnesses, targets, reach):
        """Locate the low waveform alone, even if a high tap is absent.

        The timestamp is the phase of a recurring pattern relative to its
        independently timed references. It is not a measured high edge.
        """
        mid, count = self.window, len(witnesses)
        tape = np.vstack((witnesses, targets))
        scores, levels = [], []
        for band, before, after in [((32, 230), 3, 120), ((110, 720), 2, 40),
                                    ((40, 550), 3, 92)]:
            signal = _filtered(tape, self.rate, band, order=4)
            lo = mid - round(self.ms * before)
            hi = mid + round(self.ms * after)
            training = signal[:count, lo:hi]
            kernel = np.median(_unit(training), axis=0)
            cosine, projection = _correlation(signal[count:, lo-reach:hi+reach], kernel)
            scores.append(cosine)
            levels.append(projection / max(1.e-12, np.median(_norm(training))))
        trace = .45*scores[0] + .25*scores[1] + .30*scores[2]
        peak = np.argmax(trace, axis=1)
        n = np.arange(len(peak))
        confidence = trace[n, peak]
        separate = abs(np.arange(trace.shape[1])-peak[:, None]) > round(3*self.ms)
        gap = confidence - np.max(np.where(separate, trace, -1.), axis=1)
        times = np.stack([peak]+[np.argmax(p, axis=1) for p in scores], axis=1)-reach
        level = levels[0][n, peak]
        match = ((confidence > .84) & (scores[0][n, peak] > .92) &
                 (scores[1][n, peak] > .60) & (gap > .07) & (level > .06) &
                 (np.ptp(times, axis=1)*1_000_000 <= self.rate*250))
        return {int(i): dict(offset=int(times[i, 0]), trials=times[i].tolist(),
                             confidence=float(confidence[i]), margin=float(gap[i]),
                             bass_level=float(level[i]),
                             similarities=[float(s[i, peak[i]]) for s in scores])
                for i in np.flatnonzero(match)}

    def evaluate(self, model, witnesses, targets, reach):
        features = self._features(targets)
        offsets, value, gap, levels, allowed = self._search(features, model[0], reach)
        subsets = [self._search(features, k, reach)[0] for k in model[1:]]
        keep = np.flatnonzero(allowed)
        if not len(keep):
            return {}
        low, high, cos, gain, wide = self._verify_bands(witnesses, targets[keep], offsets[keep])
        results = {}
        for n, i in enumerate(keep):
            if (abs(high[n, 0]) * 1_000_000 > 50 * self.rate or cos[n] < .55 or
                    max(abs(wide[n])) * 1_000_000 > 50 * self.rate or
                    max(abs(low[n])) * 1_000_000 > 220 * self.rate or
                    gain[n, 0] < .35 or gain[n, 1] < .3):
                continue
            t = int(offsets[i])
            times = [t, *[int(q[i]) for q in subsets], int(high[n, 0])+t,
                     *[int(q)+t for q in low[n]], *[int(q)+t for q in wide[n]]]
            if (max(times)-min(times)) * 1_000_000 > 250 * self.rate:
                continue
            results[int(i)] = dict(offset=t, trials=times, joint=float(value[i]),
                                   margin=float(gap[i]), similarities=levels[i].tolist(),
                                   tap_gain=gain[n].tolist(), tap_cosine=float(cos[n]),
                                   low_lags=low[n].tolist(), high_lags=high[n].tolist(),
                                   wide_lags=wide[n].tolist())
        return results


def _extract(source, indices, window):
    cut = source[np.asarray(indices)[:, None]+np.arange(-window, window)]
    return cut.mean(axis=2, dtype="f8")


def _held_out(source, ticks, detector, bar, wanted):
    """Exclude the complete examined bar before detecting any reference."""
    window = detector.window
    for subject in sorted({i // bar for i in wanted}):
        section = np.arange(max(0, (subject-16)*bar), min(len(ticks), (subject+17)*bar))
        train = section[section//bar != subject]
        if len(train) < bar*3:
            continue
        left = max(0, int(ticks[train[0]]) - window * 2)
        right = min(len(source), int(ticks[train[-1]]) + window * 2)
        inspected = inspect_sharp(source[left:right], ticks[train]-left, detector.rate,
                                  origin=left, beats_per_bar=bar//4)
        for phase in range(4):
            all_targets = [int(i) for i in section if i//bar == subject and i % 4 == phase
                           and window <= ticks[i] <= len(source)-window]
            test = [i for i in all_targets if i in wanted]
            if not test:
                continue
            ids, centres = [], []
            for item in inspected["cells"]:
                slot, at = int(train[item["slot"]]), item["slope_start"]
                if (slot % 4 != phase or not window <= at <= len(source)-window or
                        min(abs(ticks[i] - at) for i in all_targets) < 2*window):
                    continue
                ids.append(slot)
                centres.append(at)
            if len({k//bar for k in ids}) < 3:
                continue
            patch = _extract(source, centres, window)
            observed = detector.train(patch, np.asarray(ids)//bar)
            if observed is None:
                continue
            chosen, models = observed
            peers = [(ids[i], centres[i]) for i in chosen]
            yield test, peers, models, patch[chosen]


def _assigned(ticks, k, offsets):
    """The entire measurement must be nearer this guide than either neighbour."""
    left = ticks[k]-ticks[k-1] if k else ticks[1]-ticks[0]
    right = ticks[k+1]-ticks[k] if k+1 < len(ticks) else ticks[-1]-ticks[-2]
    return bool(-left < 2*min(offsets) and 2*max(offsets) < right)


def bass_taps(source, guides, rate, *, beats_per_bar, origin=0, examine=None,
              inspect_bass=False):
    """Inspect every requested sixteenth against other bars of this stereo take.

    Report the high edge that co-occurs with a recurrent bass waveform, not
    the earlier beginning of a sustained bass note. All returned frame and
    guide positions are absolute source samples. Unmeasured slots stay empty.
    """
    if (type(beats_per_bar) is bool or not isinstance(beats_per_bar, Integral)
            or beats_per_bar not in (3, 4) or isinstance(origin, bool)
            or not isinstance(origin, Integral) or origin < 0):
        raise ValueError("Invalid clock origin or meter")
    if type(inspect_bass) is not bool:
        raise ValueError("inspect_bass must be boolean")
    ticks = _check_inputs(source, guides, rate, fast=True)
    try:
        selected = range(len(ticks)) if examine is None else list(examine)
    except TypeError as exc:
        raise ValueError("Invalid positions") from exc
    if any(not isinstance(i, Integral) or isinstance(i, bool) or not 0 <= i < len(ticks)
           for i in selected):
        raise ValueError("Invalid position")
    wanted = set(map(int, selected))
    origin, rate, meter = int(origin), int(rate), int(beats_per_bar)
    detector = _Detector(rate)
    cells, bodies, outside = [], [], []
    for test, peers, models, patches in _held_out(source, ticks, detector, 4*meter, wanted):
        clips = _extract(source, ticks[test], detector.window)
        reach = detector.reach

        def append(results, status, rows):
            for index, result in results.items():
                k = test[index]
                guide = int(ticks[k])+origin
                offsets = result.pop("trials")
                frames = [guide+z for z in offsets]
                dest = rows if _assigned(ticks, k, offsets) else outside
                dest.append(dict(slot=k, guide=guide, frame=frames[0], measurements=frames,
                                 corroborating_frames=[min(frames), max(frames)],
                                 peer_slots=[q for q, _ in peers],
                                 peer_frames=[f+origin for _, f in peers],
                                 status=status, **result))

        if inspect_bass:
            append(detector.bass_shapes(patches, clips, reach), "bass_phase", bodies)
        append(detector.evaluate(models, patches, clips, reach), "bass_tap", cells)
    report = dict(cells=sorted(cells, key=lambda x: x["slot"]), examined=len(wanted),
                  unassigned=sorted(outside, key=lambda x: x["slot"]),
                  status="measured", advisory_only=True,
                  scope="Repeated bass and tap in stereo only. No classification or clock edits.")
    if inspect_bass:
        report["bass_phase"] = sorted(bodies, key=lambda x: x["slot"])
    return report
