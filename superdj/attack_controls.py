"""Recheck the actual instrument detector on zero and four layer delays.

The broad comparison remains in the replay. A generic coherence test cannot
stand in for a burst or a bass envelope. Use the same initial observation
and search for the attack again, independently of its recorded result.
"""
from __future__ import annotations

from numbers import Integral

import numpy as np

from . import pulse_bass_rise, pulse_corners, pulse_doublet, pulse_noise_rise
from .pulse_delay import _ramp_lag, displaced_rise, local_delay
from .pulse_joint import _guard, checked_span
from .pulse_native_edge import (consensus_source, rise_levels, stable_source, strong_edge,
                                _weak_trial, transfer)
from .pulse_spatial import local_fits, source_fronts


KINDS = frozenset({"noise_burst", "slope_pair", "bass_envelope", "noise_variance"})


def proofs(rows):
    for i, row in enumerate(rows):
        if row["slot"] != i:
            raise ValueError("Non-contiguous observation table")
        main = (row.get("event") or {}).get("proof")
        candidates = ([main] if isinstance(main, dict) else []) + list(row.get("secondary_onsets", ()))
        for p in candidates:
            kind = p.get("validation", {}).get("method")
            if kind not in KINDS:
                continue
            if (p["slot"] != i or p.get("source_method") != kind or
                    not _integer(p.get("frame")) or not _integer(_seed(p, kind))):
                raise ValueError("Invalid instrument clock")
            yield i, p, kind


def _integer(v):
    return isinstance(v, Integral) and not isinstance(v, bool)


def _seed(p, kind):
    other = p.get("superseded")
    if kind in ("slope_pair", "bass_envelope") or kind == "noise_variance" and other:
        return (other or {}).get("frame")
    return p.get("prior_frame")


def _measure(x, y, seed, kind, rate, model):
    if kind == "noise_burst":
        row = pulse_doublet._noise(x, y, seed, rate)
        if row and pulse_doublet._supported(x, y, row[0], rate, row[2]):
            return row[0], row[2]
        return
    if kind == "slope_pair":
        return pulse_corners._locate(x, y, seed, rate)
    if kind == "noise_variance":
        return pulse_noise_rise._locate(x, y, seed, rate)
    if kind == "bass_envelope":
        return pulse_bass_rise._estimate(x, y, seed, rate, model)
    raise ValueError("Unknown instrument control")


def _challenge(source, layer, proof, kind, rate, model=None):
    """Report every reevaluation, even if the neutral trial fails."""
    seed = int(_seed(proof, kind))
    stamp = int(proof["frame"])
    radius = round(rate*.106)
    wide, short = round(rate*.017), round(rate*.0005)
    origin = seed-radius
    result = dict(slot=proof["slot"], kind=kind, action=proof["action"], seed=seed, frame=stamp,
                  trials=[], passed=False)
    if origin < wide or seed+radius+wide > min(len(source), len(layer)):
        return dict(result, status="edge")
    if kind == "bass_envelope":
        if not model or not _integer(model.get("frame")):
            return dict(result, status="no_source_fit")
        model = dict(model, frame=int(model["frame"])-origin)
    x = source[origin:origin+2*radius]
    for shift in (0, -wide, wide, -short, short):
        y = layer[origin+shift:origin+shift+2*radius]
        observed = _measure(x, y, radius, kind, rate, model)
        event = None
        if observed:
            at, detail = observed
            delay = detail["broadband_delay"]["lag"]
            if (detail["method"] != kind or not _integer(at) or not 0 <= at < len(x)
                    or not np.isfinite(delay) or abs(delay)*1.e6 > rate*50
                    or len(detail.get("matches", {})) != 2):
                raise ValueError("Incomplete instrument validation")
            event = dict(frame=int(at)+origin, delay=delay)
        result["trials"].append([shift, event])
    first, *moved = [z for _, z in result["trials"]]
    if not first or first["frame"] != stamp:
        return dict(result, status="different_reference")
    if any(v is not None for v in moved):
        return dict(result, status="displaced_match")
    return dict(result, status="verified", passed=True)


def _trace(x, y, g, rows, i, raw, rate):
    """Explain which independent check stops a proposed source time.

    Source remeasurement happens before consulting the old offset. Even a
    repeatable time in the undivided waveform cannot clear a drum decision.
    """
    t = raw.get("frame")
    result = dict(slot=i, method=raw["reason"], frame=t, current=rows[i].get("frame"),
                  reason=rows[i]["reason"])
    if t is None:
        return dict(result, status="no_source")
    trials = stable_source(x, g, rate, {i: t})
    consensus = consensus_source(x, g, rate, {i: t})
    free = _ramp_lag(x, y, t, rate)
    broad = local_delay(x, y, t, rate)
    wave = _guard(x, y, t, rate)
    eligible = strong_edge(x, raw, rate)
    detail = _weak_trial(x, raw, rate)
    only = [{} for _ in rows]
    only[i] = raw
    measured, _ = transfer(x, y, g, rows, only, rate, 0)
    lag = broad["lag"] if broad else None
    proposal = next((p for p in measured if p["slot"] == i), None)
    if rows[i].get("frame") == t:
        status = "source_agrees"
    elif rows[i].get("frame") is not None:
        status = "different_selected_time"
    elif not eligible and not detail:
        status = "weak_source"
    elif not consensus:
        status = "unstable_source"
    elif proposal:
        status = "candidate_only"
    elif displaced_rise(free, rate):
        status = "displaced_rise"
    elif lag is not None and abs(lag)*1.e6 > rate*125:
        status = "broadband_conflict"
    elif raw["reason"] in ("variance", "isolated_step") and lag is None:
        status = "no_broadband_support"
    elif not wave:
        status = "no_waveform_confirmation"
    else:
        status = "no_dual_confirmation"
    return dict(result, status=status, strong=eligible, weak=detail, trials=trials.get(i, []),
                consensus=i in consensus, ramp=free, lag=lag, waveform=bool(wave),
                layer_levels=rise_levels(y, t, rate), accepted_for_review=bool(proposal))


def inspect(source, layer, rows, rate, *, investigate=()):
    x, g, offset = checked_span(source, layer, rows, rate, 0)
    if offset or len(x) != len(source) or np.shares_memory(source, layer) or np.array_equal(x, layer):
        raise ValueError("Expected distinct, complete stereo and drum estimates")
    checks = list(proofs(rows))
    positions = set(investigate)
    if any(not _integer(i) or not 0 <= i < len(rows) for i in positions):
        raise ValueError("Invalid review index")
    needed = positions | {i for i, _, kind in checks if kind == "bass_envelope"}
    with local_fits():
        raw = source_fronts(x, g, rate, mask=np.isin(np.arange(len(rows)), sorted(needed))) if needed else []
        extra = []
        for i, p, kind in checks:
            model = None
            if kind == "bass_envelope":
                if raw[i]["reason"] == "spectrum" and raw[i]["frame"] == _seed(p, kind):
                    model = (raw[i].get("evidence") or {}).get("stereo")
            extra.append(_challenge(x, layer, p, kind, rate, model))
        diagnostics = [_trace(x, layer, g, rows, i, raw[i], rate) for i in sorted(positions)]
    return dict(supplement=extra, investigation=diagnostics, advisory_only=True)
