"""Audit one historical source against both its dry deck and its released FLAC.

The primary detector runs on stereo and a local percussion view at the
original rate. All time shifts are relative to the specified render map.
Potential stereo-only refinements never stand in for these measurements.
"""
from __future__ import annotations

import ctypes
import hashlib
import json

import numpy as np

from superdj import onset_dry as dry, onset_review as review, onset_route as route
from superdj.resource_limits import load_settings
from superdj.review_events import analyze_percussion
from tools import album_clock
from tools.benchmark_album_history import RATE, require


def stereo_hash(audio):
    require(audio.ndim == 2 and audio.shape[1] == 2 and audio.dtype == np.float32
            and np.isfinite(audio).all(), "native stereo")
    return hashlib.sha256(np.ascontiguousarray(audio, dtype="<f4")).hexdigest()


def proof_hash(data):
    raw = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def separate(pcm, devices):
    """Use the verified local stereo model. No resampling in this native test."""
    import torch
    from demucs.apply import apply_model
    from tools.review_local_separator import local_separator

    require(load_settings().enabled and devices, "resource profile")
    device, model = local_separator(tuple(devices))
    memory = (ctypes.c_ulonglong * 8)()
    memory[0] = ctypes.sizeof(memory)
    if (not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory))
            or memory[2] <= (load_settings().memory_headroom_gib + 1) * 2**30):
        raise RuntimeError("Insufficient headroom for local separation")
    require(model.samplerate == RATE and pcm.dtype == np.float32 and pcm.ndim == 2
            and pcm.shape[1] == 2, "model time base")
    stereo = torch.from_numpy(pcm.T.copy())
    mono = stereo.mean(0)
    mean, std = mono.mean(), mono.std()
    require(float(std) > 1.e-7, "silent separation view")
    with torch.inference_mode():
        estimates = apply_model(model, ((stereo-mean)/std)[None], shifts=0, split=True,
                                overlap=.25, device=device, segment=7.8, num_workers=0)
        layer = (estimates[0, model.sources.index("drums")].cpu()*std+mean).T.numpy().copy()
    require(layer.shape == pcm.shape and layer.dtype == pcm.dtype and np.isfinite(layer).all(),
            "separated layer")
    return layer


def window(lane, raw):
    x = lane["x"]
    return max(0, x[0]-2*RATE), min(len(raw), x[-1]+2*RATE)


def detect(stereo, layer, ticks, meter):
    """Do not supply tags, old lags, final samples or reference positions."""
    require(stereo.shape == layer.shape and not np.shares_memory(stereo, layer), "independent views")
    results = analyze_percussion(stereo, layer, np.asarray(ticks, dtype=np.int64),
                                 RATE, beats_per_bar=meter)
    out = []
    for i, (row, guide) in enumerate(zip(results, ticks, strict=True)):
        require(i == row["slot"] and row["guide"] == guide, "input guide changed")
        event = row.get("event")
        frame = row.get("frame")
        if not event or frame is None or row.get("clipped") or event.get("clipped"):
            delta = None
        else:
            require(0 <= route._integer(frame) < len(stereo), "hit outside source")
            delta = int(frame)-guide
        out.append([delta, row.get("reason") or "unconfirmed"])
    return out


def preflight(raw, deck, lane, y, side, native, separator):
    """Record all five readings before any reference to the opposing side or mix."""
    anchors, plans = album_clock.clocks(lane, y)
    mapped = album_clock.map_deck(anchors, side, native)
    require(len(deck) == y[-1] and mapped[0][-1] <= len(raw), "historical trim")
    lo, hi = window(lane, raw)
    x = np.ascontiguousarray(raw[lo:hi])
    stereo = stereo_hash(x)
    drums = separator(x)
    d = stereo_hash(drums)
    measurements, links = {}, {}
    for kind, guides in plans.items():
        ticks = [t-lo for t in guides[0][:-1]]
        observations = detect(x, drums, ticks, lane["meter"])
        marks = album_clock.project(observations, guides, mapped)
        records = dry.measure(raw, deck, marks, RATE)
        measurements[kind] = dict(events=observations, dry=records)
        links[kind] = marks
    require(stereo_hash(x) == stereo and stereo_hash(drums) == d, "changed measurement input")
    return dict(native=native, lo=lo, hi=hi, stereo=stereo, drums=d, tracks=measurements), links


def _link(proof, key):
    checks = [[v["delta"], v["probe"]["status"], v["signed"]] for v in proof["observations"]]
    record = [checks, proof["negatives"]]
    require(review.interval(key, record, RATE) == proof["stable_range"], "changed aggregate")
    return record


def follow(raw, deck, other, mix, links):
    """Supply the release only after both preflights have been sealed."""
    require(len(deck) == len(other) == len(mix), "release alignment")
    require(not np.shares_memory(deck, other), "opposing control")
    logs = {}
    for kind, markers in links.items():
        values = []
        for mark in markers:
            if mark["status"] != "measured":
                values.append(None)
                continue
            at, target = mark["source"], mark["target"]
            a = route.recheck_sum(raw, mix, other, at, target, RATE)
            b = route.recheck_sum(deck, mix, other, target, target, RATE)
            values.append([_link(a, "master"), _link(b, "transfer")])
        logs[kind] = values
    return logs
