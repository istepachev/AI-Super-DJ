"""Source-only order of inspection for a proposed stretch.

The scores are rankings within one overlap. They are neither probabilities
nor permission to skip an attack, reject a pair, or relax a timing check.
No filename, renderer result, approval or post-stretch clock is consulted.
"""
from functools import lru_cache
import json
from math import isfinite
from numbers import Integral, Real
from pathlib import Path
from statistics import median

import numpy as np


@lru_cache(maxsize=1)
def _profile():
    path = Path(__file__).with_name("profiles") / "attack-priority-v1.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["schema"] != 1 or data["loss_weight"] <= 0:
        raise ValueError("Invalid source priority profile")
    return data


def _number(x):
    return float(x) if isinstance(x, Real) and not isinstance(x, bool) and isfinite(x) else None


def _indexed(events):
    if not isinstance(events, (list, tuple)):
        return {}
    return {p["beat"]: p for p in events if isinstance(p, dict)
            and isinstance(p.get("beat"), Integral) and not isinstance(p["beat"], bool)}


def _features(source, mapping, bass):
    n = len(mapping)-1
    if n < 2:
        return []
    events = source.get("events") or []
    e = _indexed(events)
    if (not e or len(e) != len(events) or min(e) < 1 or max(e) >= n
            or any(not isinstance(p, dict) or p.get("beat", i) != i for i, p in enumerate(mapping))):
        return []
    points = [[_number(p.get(k)) for k in ("source_seconds", "output_seconds")] for p in mapping]
    if any(None in p for p in points):
        return []
    clock = np.array(points)
    diff = np.diff(clock, axis=0)
    if (diff <= 0.).any():
        return []
    rates = diff[:, 0]/diff[:, 1]
    contract = source.get("native_mixture_reference") or {}
    views = contract.get("visibility") or {}
    visible = {k: _indexed(views.get(k)) for k in
               ("canonical_primary", "initial_front", "mixture_bass", "canonical_initial_front")}
    needs = [set(contract.get(k) or []) for k in
             ("initial_front_required_beats", "canonical_primary_required_beats")]
    needs.extend(set(bass.get(k, ())) for k in ("mixture", "estimate"))
    hits = {i: _number(p.get("offset_seconds")) or 0. for i, p in e.items()}
    center = float(median(hits.values()))
    vectors = []
    for i in range(1, n):
        event = e.get(i, {})
        offset = hits.get(i, 0.)
        stamp = _number(event.get("source_seconds"))
        local = [abs(offset-hits[j]) for j in range(max(1, i-2), min(i+3, n))
                 if j != i and j in hits]
        point = dict(signed=offset, rate=float(max(abs(rates[i-1:i+1]-1))),
                     rate_up=float(rates[i]-1), phase=abs(offset-center),
                     source_shift=abs(stamp-points[i][0]) if stamp is not None else None,
                     nearby=sum(j in hits for j in range(i-3, i+4) if j != i),
                     jump=max(local, default=0.), jump_min=min(local, default=0.),
                     template=_number(event.get("source_template_correlation")),
                     margin=_number(event.get("source_template_margin")),
                     front_count=sum(i in s for s in needs), need0=int(i in needs[0]),
                     prev=abs(offset-hits.get(i-1, 0.)) if i > 1 else None)
        gaps = []
        for label, key in (("primary", "canonical_primary"), ("initial", "initial_front"),
                           ("low", "mixture_bass"), ("causal", "canonical_initial_front")):
            item = visible[key].get(i, {})
            gap = _number(item.get("alternative_peak_margin"))
            point[label+"_gap"] = gap
            if gap is not None:
                gaps.append(gap)
            delay = _number(item.get("native_reference_delay_seconds"))
            point[label+"_delay"] = abs(delay) if delay is not None else None
        point["own_gap"] = min(gaps, default=None)
        vectors.append(point)
    for i, point in enumerate(vectors, 1):
        js = [j for j in range(i-4, i+5) if i != j and j in hits]
        diff = [abs(point["signed"]-hits[j]) for j in js]
        point.update(near_abs=max((abs(hits[j]) for j in js), default=None),
                     near_delay=max((vectors[j-1]["initial_delay"] or 0. for j in js), default=None),
                     near_req=sum(vectors[j-1]["front_count"] for j in js),
                     phase_mean=sum(diff)/len(diff) if diff else None,
                     phase_sum=abs(sum(hits[j] for j in js)-len(js)*point["signed"]) if js else None)
    return vectors


def _score(features, model):
    total = np.full(len(features), model["bias"], dtype=float)
    columns = {}
    for rule in model["rules"]:
        key = rule["feature"]
        if key not in columns:
            columns[key] = np.asarray([p[key] for p in features], dtype=float)
        x = columns[key]
        lower, upper, absent = rule["points"]
        total += np.where(~np.isfinite(x), absent, np.where(x <= rule["ceiling"], lower, upper))
    return total


def inspection_order(source, mapping, bass):
    """Prioritize a quarter of the interior beats. The full audit stays mandatory."""
    features = _features(source, mapping, bass)
    if not features:
        return None
    model = _profile()
    loss = _score(features, model["loss"])
    timing = _score(features, model["timing"])
    rank = np.logaddexp(timing, np.log(model["loss_weight"])+loss)
    take = (len(rank)+3)//4
    def first(x, k):
        return (np.argsort(-x, kind="stable")[:k]+1).tolist()
    from .attack_priority import inspection_stages
    full = inspection_stages(features, first(rank, len(rank)))
    return dict(model="attack-priority-v1", source_only=True, advisory_only=True,
                complete_inspection=full,
                output_measured=False, total_beats=len(rank), inspect_first=first(rank, take),
                loss=first(loss, min(3, take)), timing=first(timing, min(3, take)))
