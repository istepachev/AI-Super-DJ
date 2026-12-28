"""Cross-check sub-beat transients on two actual decks before their handoff.

Keep the existing quarter-note clock and every downstream rhythm/energy gate.
Evidence is bound to the exact local samples, including later deck corrections.
"""
from __future__ import annotations

import hashlib
from collections import Counter

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from .review_layers import lock_review_cell, review_layers, shift_review_band
from .source_deck_fronts import _match

EPOCH = "paired-layers-v1"


def _fingerprint(patch):
    return hashlib.sha256(np.asarray(patch, dtype="<f4").tobytes()).hexdigest()


def observe(source, deck, source_frames, controls, rate):
    """Use the source grid only to find windows, never as observed attacks."""
    radius = round(.14 * rate)
    if (rate < 16000 or len(source_frames) != len(controls) or
            not np.all(np.diff(controls) > 0) or not np.all(np.diff(source_frames) > 0)):
        return []
    evidence = []
    for slot in range(1, len(controls)-1):
        if slot % 4 == 0:
            continue
        target, native = int(controls[slot]), int(source_frames[slot])
        if min(native, len(source)-native, target, len(deck)-target) < radius:
            continue
        hits = review_layers(source, deck, native, target, rate)
        if hits:
            evidence.append(dict(slot=slot, target=target, hits=hits,
                                 pcm=_fingerprint(deck[target-radius:target+radius])))
    return evidence


def measure_windows(source_path, deck_path, warp, windows, rate):
    """Collect small witnesses before rolling storage releases the native clip."""
    evidence = {}
    with sf.SoundFile(source_path) as source, sf.SoundFile(deck_path) as output:
        if any(f.channels != 2 or f.samplerate != rate for f in (source, output)):
            return evidence
        for role, window in windows.items():
            if not window or not window.clock:
                continue
            clock = window.clock
            mapping = warp["input_output_beat_mapping"][role]
            controls = clock["output_frames"]
            length = int(controls[-1])
            origin = 0 if role == "head" else output.frames-length
            if (not mapping or origin < 0 or len(mapping) != clock["beats"]+1 or
                    [round(p["output_seconds"]*rate)-origin for p in mapping] != controls[::4]):
                continue
            native = np.interp(clock["phase"], np.arange(len(mapping)),
                               [p["source_seconds"] for p in mapping])
            native = np.rint((native-warp["trim_start_seconds"])*rate).astype(int)
            first, last = max(0, int(native[0])), min(source.frames, int(native[-1]))
            if first >= last:
                continue
            source.seek(first)
            output.seek(origin)
            evidence[role] = observe(source.read(last-first, dtype="float32"),
                                     output.read(length, dtype="float32"),
                                     native-first, controls, rate)
    return evidence


def _lag(before, after, rate, band, offset):
    """Match the moving or protected component independently of the other."""
    if isinstance(band, tuple):
        kind = "bandpass"
    else:
        kind = "highpass" if band > 0 else "lowpass"
        band = abs(band)
    filt = butter(5, band, btype=kind, fs=rate, output="sos")
    src, dst = (sosfiltfilt(filt, x.astype("float64"), axis=0) for x in (before, after))
    centre = len(dst)//2
    pad, end = round(.00045*rate), round(.01156*rate)
    reach = max(abs(offset)+round(.003*rate), round(.015*rate))
    ref = src[centre-pad+offset:centre+end+offset]
    span = dst[centre-pad-reach:centre+end+reach]
    pos, peak, other = _match(span, ref, round(.00054*rate))
    return dict(lag=pos-reach, score=peak, competitor=other)


def _upper(patch, rate, shift):
    centre = len(patch)//2
    result, start, component = shift_review_band(patch, rate, centre+shift, centre, low=1650)
    moved = _lag(patch, result, rate, 2400, shift)
    mid = _lag(patch, result, rate, (250, 1000), 0)
    bass = _lag(patch, result, rate, -185, 0)
    if (moved["lag"] or moved["score"] < .90 or moved["competitor"] > .4 or
            any(r["lag"] or r["score"] < .999 for r in (mid, bass))):
        raise ValueError("Upper component cannot be isolated from the protected onset")
    check = patch.astype("float64")
    check[start:start+len(component)] -= component
    check[start-shift:start-shift+len(component)] += component
    if np.max(np.abs(check-result)) > 4e-8:
        raise ValueError("Unexpected change outside the selected component")
    return result, dict(upper=moved, mid=mid, bass=bass)


def _isolated(patch, rate, shift, gap):
    centre = len(patch)//2
    # A sharp high-frequency edge can ride over a sustained low note.
    # Whole-deck translation is unsafe when it would move that note too.
    bass = sosfiltfilt(butter(5, 185, btype="lowpass", fs=rate, output="sos"),
                       patch.astype("float64"), axis=0)
    hit = centre+shift
    prior = bass[hit-round(.032*rate):hit-round(.008*rate)]
    onset = patch[hit:hit+round(.012*rate)]
    if np.mean(prior**2) > .005*np.mean(onset**2):
        raise ValueError("Sustained bass under isolated attack")
    start, body, _ = lock_review_cell(patch, rate, centre+shift, centre,
                                     centre-gap, centre+gap)
    result = patch.copy()
    result[start:start+len(body)] = body
    extent = round(.0088*rate)
    ref = patch[centre+shift-extent:centre+shift+extent].astype("float64")
    reach = abs(shift)+round(.009*rate)
    pos, peak, other = _match(result[centre-extent-reach:centre+extent+reach].astype("float64"),
                              ref, round(.00054*rate))
    if pos != reach or peak < .999 or other >= .8:
        raise ValueError("Ambiguous isolated hit after transport")
    return result, dict(stereo=dict(lag=pos-reach, score=peak, competitor=other))


def _proposal(slot, hits, peer, rate):
    near = round(.0006 * rate)
    reference = [h for h in peer if abs(h["offset"]) <= near and h["correlation"] >= .80]
    if len(reference) != 1:
        return None
    if len(hits) == 1:
        event = hits[0]
        if event["rise_db"] < 6 or event["correlation"] < .95:
            return None
        mode = "isolated"
    elif len(hits) == 2 and slot % 4 == 2:
        first, event = hits
        if (abs(first["offset"]) > near or first["correlation"] < .90 or
                event["power_db"] < first["power_db"]+6 or event["correlation"] < .90 or
                event["offset"] <= 0):
            return None
        mode = "upper"
    else:
        return None
    if not .003*rate < abs(event["offset"]) <= .025*rate:
        return None
    return mode, event, reference[0]


def align_pair(decks, voices, evidence, controls, rate):
    """Choose one moving side per cell. Never overwrite the original decks."""
    result = list(decks)
    report = dict(algorithm=EPOCH, edits=[], skipped={}, paired_cells=0)
    skipped = Counter()
    radius = round(.14*rate)
    guard = round(.05*rate)
    rows = [{row["slot"]: row for row in side} for side in evidence]
    for slot in sorted(rows[0].keys() & rows[1].keys()):
        if slot % 4 == 0 or not 0 < slot < len(controls)-1:
            continue
        t = int(controls[slot])
        region = slice(t-radius, t+radius)
        if (t < radius or t+radius > min(map(len, decks)) or
                any(row[slot]["target"] != t or row[slot]["pcm"] != _fingerprint(x[region])
                    for row, x in zip(rows, decks))):
            skipped["changed_pcm"] += 1
            continue
        report["paired_cells"] += 1
        hits = [side[slot]["hits"] for side in rows]
        choices = [(j, option) for j in (0, 1)
                   if (option := _proposal(slot, hits[j], hits[1-j], rate))]
        if len(choices) != 1:
            continue
        j, (mode, event, reference) = choices[0]
        shift = event["offset"]
        # A regular native displacement can be swing. Preserve it unless
        # there is independent evidence of a separate upper layer.
        if (mode == "isolated" and abs(event["native_offset"]) > .003*rate and
                sum(any(abs(event["native_offset"]-r["native_offset"]) < .002*rate
                        for r in rows[j].get(k, {}).get("hits", []))
                    for k in (slot-8, slot-4, slot+4, slot+8)) >= 2):
            skipped["native_pattern"] += 1
            continue
        patch = decks[j][region]
        vocal = voices[j]
        if vocal is not None and np.sum(vocal[region]**2) > .001*np.sum(patch**2):
            skipped["foreground"] += 1
            continue
        spacing = min(radius, t-int(controls[slot-1]), int(controls[slot+1])-t)
        gap = spacing-guard
        if gap <= 0:
            continue
        try:
            if mode == "upper":
                fixed, proof = _upper(patch, rate, shift)
            else:
                fixed, proof = _isolated(patch, rate, shift, spacing)
        except ValueError:
            skipped["unverified"] += 1
            continue
        if (not np.isfinite(fixed).all() or np.max(np.abs(fixed)) >= 1 or
                not np.array_equal(fixed[:radius-gap], patch[:radius-gap]) or
                not np.array_equal(fixed[radius+gap:], patch[radius+gap:])):
            skipped["guard"] += 1
            continue
        changed = np.any(fixed != patch, axis=1)
        if not np.array_equal(result[j][region][changed], patch[changed]):
            skipped["overlapping_edits"] += 1
            continue
        if result[j] is decks[j]:
            result[j] = decks[j].copy()
        result[j][region][changed] = fixed[changed]
        report["edits"].append(dict(slot=slot, deck="AB"[j], target=t, mode=mode,
                                    before=shift, native=event["native_offset"],
                                    source_match=event["correlation"], after=0,
                                    peer=reference["offset"], verification=proof))
    report["skipped"] = dict(skipped)
    return (*result, report)


def pcm_key(decks, controls, rate):
    """Bind a reviewed edit list to both actual inputs and their timing."""
    digest = hashlib.sha256(np.asarray([rate, *controls], dtype="<i8").tobytes())
    for audio in decks:
        digest.update(_fingerprint(audio).encode("ascii"))
    return digest.hexdigest()


def replay_reviewed(decks, controls, rate, review):
    """Reproduce a human-reviewed stereo pair only on the exact PCM and clock.

    A reviewed edit can authorize an intentional displacement or a masked hit
    that must be left alone during automatic selection. Both resulting streams
    must match the reviewed output before they may reach the ordinary mixer.
    """
    if (len(decks) != 2 or len(controls) < 2 or controls[0] != 0
            or not np.all(np.diff(controls) > 0) or
            any(x.shape != (controls[-1], 2) or x.dtype != np.float32
                or not np.isfinite(x).all() for x in decks)):
        raise ValueError("Expected finite float32 stereo decks on the shared clock")
    if review["input"] != pcm_key(decks, controls, rate):
        raise ValueError("Reviewed attacks belong to different decks or controls")
    result = [x.copy() for x in decks]
    bands = {"upper": (1650, None), "mid": (220, 1520), "clap": (475, None)}
    seen = set()
    for edit in review["edits"]:
        lane, slot, shift, mode = (edit[k] for k in ("deck", "slot", "before", "mode"))
        if (lane not in ("A", "B") or type(slot) is not int or
                not 0 < slot < len(controls)-1 or type(shift) is not int or
                (lane, slot) in seen or not 0 < abs(shift) <= .025*rate):
            raise ValueError("Invalid reviewed attack")
        seen.add((lane, slot))
        j = "AB".index(lane)
        t = int(controls[slot])
        if mode == "isolated":
            start, part, _ = lock_review_cell(result[j], rate, t+shift, t,
                                               int(controls[slot-1]), int(controls[slot+1]))
            result[j][start:start+len(part)] = part
        elif mode in bands:
            low, high = bands[mode]
            result[j], _, _ = shift_review_band(result[j], rate, t+shift, t, low=low,
                                                 high=high, end_before=t if mode == "clap" else None)
        else:
            raise ValueError("Unknown reviewed attack mode")
    if pcm_key(result, controls, rate) != review["output"]:
        raise ValueError("Replayed samples differ from reviewed audio")
    return (*result, dict(algorithm=EPOCH, reviewed=True, edits=review["edits"],
                          input=review["input"], output=review["output"]))
