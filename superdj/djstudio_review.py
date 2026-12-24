"""Waveform and source-referenced timing for separate DJ.Studio review copies."""

from copy import deepcopy
import hashlib
from io import BytesIO
import json
from math import gcd
from uuid import uuid4
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

from .review_layers import review_layers
from .sample_locked_deck import lock_attack_samples, locate_preserved_attack
from .source_deck_fronts import _match, measure_deck_fronts


VIEW_RATE = 44100
VIEW_STRIDE = 256


def wave_view(samples, rate):
    """Two planes of summaries on the overview clock, not the file clock.

    Resampling is confined to the disposable preview. The embedded media,
    time map and every cue retain the original sample clock.
    """
    if (not isinstance(rate, (int, np.integer)) or not 8000 <= rate <= 384000
            or samples.ndim != 2 or samples.shape[1] not in (1, 2)
            or not len(samples) or not np.isfinite(samples).all()):
        raise ValueError("Invalid waveform or sample rate")
    x = samples.astype(np.float64, copy=False)
    if rate != VIEW_RATE:
        divisor = gcd(rate, VIEW_RATE)
        x = resample_poly(x, VIEW_RATE // divisor, rate // divisor, axis=0)
    n = (len(x) + VIEW_STRIDE - 1) // VIEW_STRIDE
    result = np.empty((2, n, 4), dtype="<f4")
    for channel in range(2):
        audio = x[:, min(channel, x.shape[1] - 1)]
        delta = np.diff(audio, prepend=audio[0])
        pad = n * VIEW_STRIDE - len(audio)
        blocks = np.pad(audio, (0, pad)).reshape(n, VIEW_STRIDE)
        slopes = np.pad(delta, (0, pad)).reshape(n, VIEW_STRIDE)
        result[channel, :, 0] = (blocks ** 2).mean(axis=1)
        result[channel, :, 1] = blocks.mean(axis=1)
        result[channel, :, 2] = np.sqrt((slopes ** 2).mean(axis=1))
        result[channel, :, 3] = np.max(np.abs(blocks), axis=1)
    return result.tobytes()


def package_review(project, decks, rate, name, cues):
    """Rebuild a self-contained two-track review without changing its mix map.

    Accept an ArchiveProject and two lists of (label, local sample) markers.
    Caller verifies the resulting audio and writes only to a new destination.
    """
    mix = deepcopy(project.mixdata)
    if (len(mix["audio"]) != 2 or len(mix["mix"]) != 2 or len(decks) != 2
            or len(cues) != 2 or len(mix["autoEffects"]) != 1
            or mix.get("jingles") or not name.strip()):
        raise ValueError("Expected a two-deck transition review")
    result = BytesIO()
    mix["name"] = name
    with ZipFile(result, "w") as archive:
        keys = set()
        for lane, (media, track, audio, markers) in enumerate(
                zip(mix["audio"], mix["mix"], decks, cues)):
            if (media["key"] != track["libraryKey"] or media["sampleRate"] != rate
                    or audio.dtype != np.float32 or audio.shape != (round(media["duration"]*rate), 2)
                    or not np.isfinite(audio).all() or np.max(np.abs(audio)) >= 1):
                raise ValueError("Review media differs in order, duration, format or rate")
            data = BytesIO()
            sf.write(data, audio, rate, format="WAV", subtype="FLOAT")
            encoded = data.getvalue()
            digest = hashlib.sha256(encoded).hexdigest()
            key = "file_" + digest
            if key in keys:
                raise ValueError("Duplicate deck")
            keys.add(key)
            filename = f"review_{'AB'[lane]}_{digest[:12]}.wav"
            media.update(key=key, size=len(encoded), fileHash=digest, importLocation=filename,
                         type="audio/wav")
            media["externalRec"]["UUID"] = digest
            track.update(libraryKey=key, structureKey=str(uuid4()))
            times = [r["time"] for r in track["beatData"]]
            beats = [r["nr"] for r in track["beatData"]]
            hot = track["cueData"]["hotCuePoints"]
            if len(markers) > len(hot) or not np.all(np.diff(times) > 0):
                raise ValueError("Invalid review cue list or time map")
            for i in range(len(hot)):
                if i >= len(markers):
                    hot[i] = dict(beat=-1, time=-1, length=0, type=0, name="", cueKey="")
                    continue
                label, frame = markers[i]
                if (not label or type(frame) is not int or not 0 <= frame <= len(audio)
                        or not times[0] <= frame/rate <= times[-1]):
                    raise ValueError("Cue outside local deck")
                hot[i] = dict(beat=float(np.interp(frame/rate, times, beats)), time=frame/rate,
                              length=0, type=5, name=label, cueKey=str(uuid4()))
            archive.writestr("audioV2/" + filename, encoded)
            archive.writestr("meta/" + key + ".view", wave_view(audio, rate))
        for filename, obj in (("mixdata.json", mix), ("settings.json", project.settings)):
            archive.writestr(filename, json.dumps(obj, ensure_ascii=False, allow_nan=False),
                             compress_type=ZIP_DEFLATED)
    return result.getvalue()


def _landmark(y, rate, low, centre=None):
    """A step in percussion energy, or a sustained rise of the bass envelope.

    A low-band landmark is *never* substituted for a missing drum transient.
    The two estimates are retained separately, including their scale spread.
    """
    ms = rate / 1000
    mid = len(y) // 2 if centre is None else centre
    power = np.mean(y ** 2, axis=1)
    cs = np.r_[0., np.cumsum(power)]
    prior = power[mid-round(55*ms):mid-round(24*ms)]
    bg = np.mean(prior) if low else np.percentile(prior, 65)
    pos = np.arange(mid-round(18*ms), mid+round((35 if low else 17)*ms))
    estimates = []
    for width in ((4, 6, 8) if low else (1, 1.7, 2.7)):
        w = round(ms * width)
        ahead = (cs[pos+w] - cs[pos]) / w
        if low:
            ceiling = np.percentile(ahead, 90)
            if ceiling < max(1.e-8, 4*bg):
                continue
            level = bg + .22 * (ceiling - bg)
            count = np.r_[0, np.cumsum(ahead > level)]
            hold = round(3*ms)
            sustained = np.flatnonzero(count[hold:] - count[:-hold] >= .94 * hold)
            if not len(sustained) or sustained[0] == 0:
                continue
            k = pos[sustained[0]]
            span = np.arange(k, k+w+1)
        else:
            before = (cs[pos] - cs[pos-2*w]) / (2*w)
            floor = .02 * ahead.max() + 1.e-11
            merit = (ahead+floor) / (before+floor)
            merit *= np.minimum(1., ahead / max(13*floor, 4*bg, 1.e-9))
            at = int(merit.argmax())
            if merit[at] < 3 or at in (0, len(pos)-1):
                continue
            k = pos[at]
            span = np.arange(k-w//2, k+w//2+1)
            level = (ahead[at]-before[at]) / np.log((ahead[at]+floor)/(before[at]+floor)) - floor
        estimates.append(int(span[np.argmin(cs[span]-level*span)] - mid))
    if len(estimates) < 2:
        return None
    centre = np.median(estimates)
    stable = [t for t in estimates if abs(t-centre) <= ms*(1.5 if low else .35)]
    if len(stable) < 2:
        return None
    return dict(offset=int(round(np.median(stable))), spread=max(stable)-min(stable))


def _bass_rise(signal, rate):
    # A late beat truncates the rising envelope in a grid-centred window.
    # Centre the level estimate on the detected sound, then demand an
    # independently stable result. Reject jumps to a different bass cycle.
    current = _landmark(signal, rate, True)
    if current is None:
        return None
    first = current["offset"]
    for _ in range(4):
        shift = current["offset"]
        if abs(shift) > .032*rate:
            return None
        found = _landmark(signal, rate, True, len(signal)//2 + shift)
        if found is None:
            return None
        delta = found["offset"]
        found["offset"] += shift
        if abs(found["offset"]-first) > .004*rate:
            return None
        if abs(delta) <= .0001*rate:
            return found
        current = found
    return None


def _witness(source, deck, rate, sos, low):
    native, output = (sosfiltfilt(sos, x, axis=0) for x in (source, deck))
    a, b = (_bass_rise(x, rate) if low else _landmark(x, rate, False)
            for x in (native, output))
    evidence = dict(native=a, rendered=b, verified=False)
    if not a or not b:
        return evidence
    # A smooth bass attack has a small, reproducible high-pass residual.
    # It cannot confirm a second percussion instrument on its own.
    if not low:
        for full, filtered, mark in ((source, native, a), (deck, output, b)):
            k = len(full)//2 + mark["offset"]
            patch = slice(k-round(.002*rate), k+round(.014*rate))
            if np.mean(filtered[patch]**2) < .001 * np.mean(full[patch]**2):
                return evidence
    # Require two independent search lengths. A periodic bass cycle often
    # has a convincing maximum and an almost equally good alternative.
    ms = rate / 1000
    radius, pre = round(31*ms), round(3*ms)
    start = len(native)//2 + a["offset"]
    matches = []
    for length in ((10, 18) if low else (5, 10)):
        end = start + round(length*ms)
        best, score, second = _match(output[start-pre-radius:end+radius],
                                     native[start-pre:end], round((3 if low else .6)*ms))
        if (best in (0, 2*radius) or score < .9 or score-second < (.045 if low else .12)):
            return evidence
        matches.append((best-radius, score))
    shift = b["offset"] - a["offset"]
    if (abs(matches[0][0]-matches[1][0]) <= ms*(.6 if low else .1)
            and max(abs(lag-shift) for lag, _ in matches) <= ms*(1.5 if low else .35)):
        evidence.update(verified=True, correlation=min(score for _, score in matches),
                        transfer_frames=shift)
    return evidence


def measure_review_fronts(source, deck, source_frames, deck_frames, rate, *, causal_front=None,
                          previous=None):
    """Preserve primary attacks and report independent band evidence per beat."""
    if rate < 16000:
        raise ValueError("Review bands require at least 16 kHz")
    rows = measure_deck_fronts(source, deck, source_frames, deck_frames, rate,
                               causal_front=causal_front)
    if previous is not None and (len(previous) != len(rows) or any(
            r["index"] != i or r["target"] != deck_frames[i] for i, r in enumerate(previous))):
        raise ValueError("Mismatched review reference")
    filters = [butter(3, band, btype="bandpass", fs=rate, output="sos")
               for band in ((700, min(8000, .45*rate)), (48, 300))]
    half = round(.090*rate)
    for row, left, right in zip(rows, source_frames, deck_frames):
        if min(left, right, len(source)-left, len(deck)-right) < half:
            continue
        src, dst = source[left-half:left+half], deck[right-half:right+half]
        if not np.isfinite(src).all() or not np.isfinite(dst).all():
            raise ValueError("Invalid band timing PCM")
        row["percussion"] = hit = _witness(src, dst, rate, filters[0], False)
        row["bass"] = _witness(src, dst, rate, filters[1], True)
        if row["offset"] is None and hit["verified"]:
            row.update(method="band_percussion", offset=hit["rendered"]["offset"],
                       source_front=int(left)+hit["native"]["offset"],
                       correlation=hit["correlation"])
        # An edit can bring a second layer inside the detector's search
        # radius. Follow the original *source* event, never the closest
        # rendered event to the beat. Keep the competing observation too.
        if previous is None:
            continue
        old = previous[row["index"]]
        if old["offset"] is None or "source_front" not in old:
            continue
        original = old["source_front"]
        tol = round(.00015*rate)
        if row["offset"] is not None and abs(row["source_front"]-original) <= tol:
            continue
        same = [r for r in review_layers(source, deck, left, right, rate)
                if abs(r["source_front"]-original) <= tol and r["correlation"] >= .90]
        if len(same) != 1:
            continue
        matched = same[0]
        if (hit["verified"] and abs(left+hit["native"]["offset"]-original) <= tol
                and abs(hit["rendered"]["offset"]-matched["offset"]) <= tol):
            matched = dict(offset=hit["rendered"]["offset"],
                           source_front=int(left)+hit["native"]["offset"],
                           correlation=hit["correlation"])
        other = {k: row.pop(k) for k in list(row)
                 if k not in ("index", "target", "bass", "percussion")}
        row.update(matched, method="same_source_layer", alternative=other)
    return rows


def bass_rise_candidates(rows, rate):
    """For a separate envelope comparison only. Never count these as kicks.

    Require sustained rises on both clocks in at least six of eight adjacent
    cells across different bars. Reject a competing confirmed transient.
    Waveform identity remains a separate, stricter test in _witness.
    """
    def stable(row):
        band = row.get("bass", {})
        return all(band.get(key) and band[key]["spread"] <= round(.0008*rate)
                   and abs(band[key]["offset"]) <= .030*rate
                   for key in ("native", "rendered"))

    candidates = {}
    for i, row in enumerate(rows):
        if row["offset"] is not None or not stable(row):
            continue
        # An intro or exit may have evidence only on one side of the cell.
        spans = [range(start, start+9)
                 for start in range(max(0, i-8), min(i+1, len(rows)-8))]
        if not any(sum(stable(rows[j]) for j in span if j != i) >= 6
                   and any(abs(i-j) == 1 and stable(rows[j]) for j in span)
                   for span in spans):
            continue
        candidates[i] = row["bass"]["rendered"]["offset"]
    return candidates


def drum_layers(source, deck, rows, layers, native_frames, rate):
    """Offer an alternative anchor for a click and drum in the same cell.

    Rank *observed* edges only. Both the source and the stretched stereo
    must have the stronger 180–1250 Hz rise on the same layer. Distance
    to the expected beat plays no part in ranking. Preserve both events.
    """
    if len(rows) != len(native_frames) or rate < 16000:
        raise ValueError("Expected a paired review clock")
    sos = butter(3, (180, 1250), btype="bandpass", fs=rate, output="sos")
    step = round(.003*rate)
    pad = round(.040*rate)

    def rise(audio, frame):
        if frame < pad or frame+pad > len(audio):
            return None
        x = sosfiltfilt(sos, audio[frame-pad:frame+pad], axis=0)
        before = np.mean(x[pad-step:pad]**2)
        after = np.mean(x[pad:pad+step]**2)
        return float(after), float(after / (before + 1.e-12))

    result = deepcopy(rows)
    for i, row in enumerate(result):
        if row["offset"] is None or "source_front" not in row:
            continue
        options = list(layers.get(4*i, ()))
        hit = row.get("percussion") or {}
        if (hit.get("verified") and hit["correlation"] >= .95
                and not any(abs(e["native_offset"]-hit["native"]["offset"]) < .0015*rate
                            for e in options)):
            options.append(dict(source_front=int(native_frames[i])+hit["native"]["offset"],
                                offset=hit["rendered"]["offset"], correlation=hit["correlation"]))

        def score(event):
            return (rise(source, event["source_front"]),
                    rise(deck, row["target"] + event["offset"]))

        primary = score(row)
        if None in primary:
            continue
        better = []
        for candidate in options:
            distance = candidate["source_front"] - row["source_front"]
            lag = candidate["offset"] - row["offset"]
            if (candidate["correlation"] < .80 or not .0025*rate < abs(distance) < .009*rate
                    or abs(distance-lag) > .00035*rate):
                continue
            strength = score(candidate)
            if None in strength:
                continue
            louder = all(p > max(1.e-8, 3*base) and gain >= 3
                         for (base, _), (p, gain) in zip(primary, strength))
            # Two comparable hits: prefer the first only when its contrast
            # clears the second by at least 4 dB on *both* clocks.
            earlier = distance < 0 and all(
                p > max(1.e-8, .5*base) and gain > max(10, 2.52*contrast)
                for (base, contrast), (p, gain) in zip(primary, strength))
            # An inferred repetition can point inside an event. Prefer a
            # directly observed early edge if it is unique and the same
            # separation is present in the source and the rendered audio.
            direct = (row.get("method") == "recurring" and distance < 0
                      and len(layers.get(4*i, ())) == 1
                      and candidate["correlation"] >= .97
                      and all(p > 1.e-8 and gain >= 3 for p, gain in strength))
            if louder or earlier or direct:
                better.append(candidate)
        if better and np.ptp([r["source_front"] for r in better]) <= .0005*rate:
            event = better[0]
            result[i] = dict(index=i, target=row["target"], method="drum_layer",
                             source_front=event["source_front"], offset=event["offset"],
                             correlation=event["correlation"], original_layer=rows[i].copy(),
                             percussion=row.get("percussion"), bass=row.get("bass"))
    return result


def translate_review_point(deck, rate, controls, i, offset):
    """Translate a selected stereo landmark without touching adjacent 16ths.

    Return a replacement region, never change the input. Keep a continuous
    copy covering the old and new positions and check for duplicate attacks.
    The caller still has to repeat the source audit and the mix check.
    """
    if (type(i) is not int or type(offset) is not int or not 0 < abs(offset) <= .030*rate
            or not 0 < 4*i < len(controls)-1 or deck.ndim != 2 or deck.shape[1] != 2
            or np.asarray(controls).dtype.kind not in 'iu'):
        raise ValueError("Invalid stereo review correction")
    left, k, right = map(int, controls[4*i-1:4*i+2])
    half = min(k-left, right-k, round(.140*rate)) - round(.018*rate)
    if (not 0 <= left < k < right <= len(deck) or half < abs(offset)+round(.066*rate)):
        raise ValueError("Not enough independent space for a review correction")
    start = k-half
    original = deck[start:k+half]
    # Keep the baseline used for re-measurement inside the translation
    # plateau too. A crossfade at -45 ms can move the envelope threshold.
    skirt = min(round(.053*rate), half-abs(offset)-round(.035*rate))
    anchors = [(t+offset, t) for t in (half-skirt, half, half+skirt)]
    part, joins = lock_attack_samples(original, rate, anchors,
                                      maximum_shift_seconds=.030)
    guard = round(.009*rate)
    lo = half + min(0, offset) - guard
    hi = half + max(0, offset) + guard
    ref = original[half+offset-guard:half+offset+guard]
    if (not np.array_equal(part[lo:hi], original[lo+offset:hi+offset])
            or locate_preserved_attack(part, ref, half, abs(offset)+guard) != half
            or not np.array_equal(part[:guard], original[:guard])
            or not np.array_equal(part[-guard:], original[-guard:])
            or np.max(np.abs(part)) >= 1):
        raise ValueError("Unverified or repeated stereo landmark")
    return start, part, joins
