"""Cross-window checks on the original stereo file, never a playback decision.

A consistent source feature may be different from the drum in a window.
Require displaced-layer controls at precisely the measured frame and in
the original role. The check is additional to the five-context comparison.
"""
from __future__ import annotations

from collections import Counter
import hashlib

import numpy as np

from . import attack_consistency
from .attack_refinement import _support
from .pulse_consensus import _integer
from .pulse_consistency import _reviewed_rows, compare_windows
from .pulse_recheck import probe_radius


def _targets(context):
    start, stop = map(_integer, (context["start"], context["stop"]))
    if not 0 <= start < stop:
        raise ValueError("Invalid observation interval")
    for slot, row in enumerate(context["rows"]):
        if _integer(row["slot"]) != slot:
            raise ValueError("Changed slot order")
        if any(row.get(k) or (row.get("event") or {}).get(k)
               for k in ("locked", "manual", "close_pair", "clipped")):
            continue
        extra = [c["frame"] for c in row.get("secondary_onsets", ())]
        seen = set()
        for idx, frame in enumerate([row.get("frame"), *extra]):
            if frame is None:
                continue
            t = start+_integer(frame)
            if not start <= t < stop:
                raise ValueError("Invalid observation time")
            key = (slot, "secondary" if idx else "primary", t)
            if key not in seen:
                yield key
                seen.add(key)


def _identity(context, rate):
    out = dict(schema="layer-challenges-v1", rate=rate)
    for k in ("source_pcm_sha256", "drums_pcm_sha256"):
        v = context[k]
        if not isinstance(v, str) or len(v) != 64 or set(v)-set("0123456789abcdef"):
            raise ValueError("Invalid PCM fingerprint")
        out[k] = v
    for k in ("start", "stop"):
        out[k] = _integer(context[k])
    return out


def _copy(x, y):
    """Reject silence and a copied, gain-scaled or polarity-inverted excerpt."""
    u, v = x.ravel().astype(float), y.ravel().astype(float)
    nx, ny = u@u, v@v
    return nx == 0 or ny == 0 or (u@v)**2 >= (1-1.e-10)*nx*ny


def layer_checks(x, drums, context, rate):
    """Use only the first crop. Do not retain or estimate unobserved frames."""
    rate = _integer(rate)
    probe_radius(rate)
    out = _identity(context, rate)
    for z, k in ((x, "source_pcm_sha256"), (drums, "drums_pcm_sha256")):
        if (z.shape != (out["stop"]-out["start"], 2) or z.dtype.kind != "f"
                or not np.isfinite(z).all()
                or hashlib.sha256(z.astype("<f4", copy=False).tobytes()).hexdigest() != out[k]):
            raise ValueError("Changed stereo crop or layer")
    items = []
    reach = round(.090*rate)+round(.017*rate)
    for slot, role, t in _targets(context):
        i = t-out["start"]
        proof = None
        if (reach <= i <= len(x)-reach
                and not _copy(x[i-reach:i+reach], drums[i-reach:i+reach])):
            proof = _support(x, drums, i, rate)
        items.append([slot, role, t, proof])
    return dict(out, items=items)


def _validate(proof, rate):
    if proof is None:
        return False
    shifts = [round(rate*v) for v in (-.017, .017, -.0005, .0005)]
    if not isinstance(proof, dict) or proof.get("rejected_shifts") != shifts:
        raise ValueError("Missing or altered displacement control")
    modes = proof["matches"]
    if not isinstance(modes, dict) or len(modes) != 2:
        raise ValueError("Two waveform observations are required")
    for mode in modes.values():
        lag = list(map(_integer, mode["lag_samples"]))
        score, margin = mode["min_correlation"], mode["min_margin"]
        if (len(lag) != 3 or max(map(abs, lag))*1_000_000 > 250*rate
                or (max(lag)-min(lag))*1_000_000 > 100*rate
                or not .7 <= score <= 1 or not .02 <= margin <= 2):
            raise ValueError("Unstable waveform control")
    delay = proof["broadband_delay"]
    trials = delay["matches"]
    lags = [_integer(w["lag"]) for w in trials]
    probes = {(_integer(w["window_ms"]), _integer(w["lead_ms"])) for w in trials}
    if (len(lags) < 2 or len(probes) != len(lags)
            or not probes <= {(24, 3), (44, 12), (32, 10), (44, 4)}
            or (max(lags)-min(lags))*1_000_000 > 100*rate
            or delay["lag"] != float(np.median(lags)) or abs(delay["lag"])*1.e6 > 125*rate):
        raise ValueError("Changed layer delay")
    return True


def _tested(report, rate):
    saved = report.get("attack_support")
    if saved is None:
        return set()
    context = report["contexts"][0]
    identity = _identity(context, rate)
    if {k: v for k, v in saved.items() if k != "items"} != identity:
        raise ValueError("Challenge does not belong to this crop")
    tested = set()
    for item, key in zip(saved["items"], _targets(context), strict=True):
        if len(item) != 4 or (_integer(item[0]), item[1], _integer(item[2])) != key:
            raise ValueError("Changed attack identity")
        if _validate(item[3], rate):
            if identity["source_pcm_sha256"] == identity["drums_pcm_sha256"]:
                raise ValueError("Copied drum layer")
            tested.add(key)
    return tested


def cross_check(reports, *, recheck, probe):
    """Compare actual windows, then challenge disputed times on both clocks."""
    report = compare_windows(reports, recheck=recheck)
    if not any(r.get("attack_support") is not None for r in reports):
        return report
    rate, meter = report["rate"], report["beats_per_bar"]
    observations = {}
    for index, record in enumerate(reports):
        passed = _tested(record, rate)
        for guide, slot, primary, other, locked in _reviewed_rows(
                record, rate, meter, tuple(record["quarter_frames"])):
            candidates = ([("primary", primary)] if primary else []) + [
                ("secondary", t) for t in other]
            group = [(*span, (slot, role, span[0]) in passed) for role, span in candidates]
            observations[index, slot] = (guide, locked, group)
    counts = Counter()
    for cell in report["cells"]:
        if cell["including_other"]["status"] != "disagreement":
            continue
        groups = []
        for index, slot in cell["window_slots"]:
            guide, locked, group = observations[index, slot]
            if guide != cell["guide"] or locked or slot % 4 != cell["subdivision"]:
                raise ValueError("Invalid or protected dispute")
            groups.append(group)
        trials = probe(cell["guide"])
        verdict = attack_consistency.decide(trials, cell["guide"], rate, groups)
        cell["attack_consistency"] = dict(verdict, trials=trials)
        counts[verdict["status"]] += 1
    report["displacement_review"] = dict(advisory_only=True, playback_changed=False,
                                         counts=dict(counts), total=sum(counts.values()))
    return report
