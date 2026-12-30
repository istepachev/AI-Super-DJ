"""Re-read actual attack positions on the final stretched deck.

This is a diagnostic witness before the two decks are mixed. It cannot
certify a later change, equalizer response or the final combined wave.
"""
from math import isfinite
from numbers import Integral

import soundfile as sf

from .pulse_map import _read
from .review_verify import search_attack


def _observe(source, rendered, source_frame, target, rate):
    pad = round(.080*rate)
    width = round(.017*rate)
    if (source_frame < 0 or target < 0 or source_frame+width > source.frames or
            target+width > rendered.frames):
        return
    begin = max(0,source_frame-pad)
    out_begin = max(0,target-pad)
    x = _read(source,begin,min(source.frames,source_frame+pad))
    y = _read(rendered,out_begin,min(rendered.frames,target+pad))
    proof = search_attack(x,source_frame-begin,y,target-out_begin,rate)
    if proof is None:
        return
    return int(proof["frame"])+out_begin, float(proof["correlation"]), float(proof["margin"])


def observe_deck(source_path, rendered_path, report, rate):
    """Measure relative to the actual shared phase map. Do not recalculate it."""
    if report["rate"] != rate:
        raise ValueError("Inconsistent subdivision rate")
    result = {}
    with sf.SoundFile(source_path) as source, sf.SoundFile(rendered_path) as rendered:
        if any(f.samplerate!=rate or f.channels!=2 for f in (source,rendered)):
            raise ValueError("Invalid audio for subdivision transfer")
        for role,part in report["roles"].items():
            if "unavailable" in part:
                result[role] = dict(unavailable=part["unavailable"])
                continue
            cells = part["cells"]
            if len(cells)!=len(part["target_frames"]):
                raise ValueError("Inconsistent subdivision evidence")
            verified, unknown, displaced, unresolved = [],[],[],[]
            for slot,(row,target) in enumerate(zip(cells,part["target_frames"])):
                guide,frame,reason,dual,estimate = row
                if frame is None or reason=="outside_clip":
                    unresolved.append(slot)
                    continue
                hit = _observe(source,rendered,frame,target,rate)
                if hit is None:
                    unknown.append(slot)
                    continue
                current,corr,margin = hit
                delta = current-target
                if dual and abs(delta)*1000 > 3*rate:
                    displaced.append(slot)
                verified.append([slot,current,delta,round(delta*1.e6/rate,3),
                                 bool(dual),round(corr,6),round(margin,6)])
            result[role] = dict(columns=["slot","observed_frame","offset_samples",
                                          "offset_us","two_signal_support","correlation","margin"],
                                measured=verified, check_slots=displaced,
                                no_distinct_match=unknown, no_source_candidate=unresolved,
                                measured_per_division=[sum(v[0]%4==k for v in verified)
                                                       for k in range(4)],
                                scope="deck before handoff, not mix approval")
            if "exact_phase" in part:
                from .attack_displacement import deck_residuals
                result[role]["transport"] = deck_residuals(part, verified, rate)
            if "audition" in part.get("advisory", {}):
                from .attack_programme import readback
                from .onset_programme import capture
                result[role]["audition"] = readback(source, rendered, part, rate, _observe)
                result[role]["audition"]["isolated"] = capture(source, rendered, part, rate)
    return result


def _paired_offsets(warp, role, points, rate, project):
    """Use integer frames on PCM. Preserve fractional predictions as such."""
    if project:
        cells = points['cells']
        if len(cells) != len(points['target_frames']):
            raise ValueError('Incomplete projected pulse grid')
        offsets = {}
        for i, (_, frame, _, dual, delay_us) in enumerate(cells):
            if frame is None or not dual or delay_us is None:
                continue
            if not isfinite(delay_us):
                raise ValueError('Invalid projected attack')
            offsets[i] = delay_us * rate / 1.e6
        return offsets
    rendered = (warp.get('rendered_subdivisions') or {}).get(role) or {}
    if 'measured' not in rendered:
        return None
    offsets, seen = {}, set()
    targets = points['target_frames']
    for slot, current, delta, _, dual, *_ in rendered['measured']:
        if (not all(isinstance(n, Integral) and not isinstance(n, bool)
                    for n in (slot, current, delta))
                or slot in seen or not 0 <= slot < len(targets)
                or current - targets[slot] != delta):
            raise ValueError('Inconsistent observed subdivision')
        seen.add(slot)
        if dual:
            offsets[int(slot)] = int(delta)
    return offsets


def pair_forecast(outgoing, incoming, rate, *, project_incoming=False, project_outgoing=False):
    """Screen two uncombined decks, independently at each subdivision.

    A and B can both meet the individual tolerance while missing each other.
    Projections, natural swing and unobserved positions cannot approve or
    reject a mix. The actual handoff may still change attack positions.
    """
    if project_outgoing and not project_incoming:
        raise ValueError('Outgoing projection requires the source-only pair')
    if not isinstance(rate, Integral) or isinstance(rate, bool) or rate <= 0:
        raise ValueError('Invalid subdivision rate')
    clocks, offsets = [], []
    for warp, role in ((outgoing, 'tail'), (incoming, 'head')):
        report = (warp or {}).get('source_subdivisions') or {}
        part = report.get('roles', {}).get(role) or {}
        if not part.get('target_frames') or 'unavailable' in part:
            return {}
        if report.get('rate') != rate or report.get('divisions') != 4:
            raise ValueError('Inconsistent pair rate or subdivision')
        targets = part['target_frames']
        if (len(targets) % 4 or any(not isinstance(t, Integral) or isinstance(t, bool)
                                    for t in targets)
                or any(x >= y for x, y in zip(targets, targets[1:]))):
            raise ValueError('Invalid paired subdivision clock')
        clocks.append([t-targets[0] for t in targets])
        project = project_incoming if role == 'head' else project_outgoing
        side = _paired_offsets(warp, role, part, rate, project)
        if side is None:
            return {}
        offsets.append(side)
    scope = dict(stage=('both sources before stretch' if project_outgoing else
                        'before incoming stretch' if project_incoming else 'before handoff'),
                 outgoing_projected=project_outgoing,
                 combined_wave_checked=False, advisory_only=True, sample_rate=rate,
                 incoming_projected=project_incoming, subdivisions_per_beat=4)
    if clocks[0] != clocks[1]:
        return dict(scope, unavailable='different phase clocks')
    n = len(clocks[0])
    a, b = offsets
    common = sorted(a.keys() & b.keys())
    gap = {i:b[i]-a[i] for i in common}
    # Projected offsets were stored to 0.001 us. Do not pretend they
    # carry sample evidence at the comparison boundary.
    eps = rate * 1.e-6 if project_incoming else 0.
    suspect = [i for i in common if abs(gap[i])*1000 > 3*rate+eps]
    fine = [i for i in common if abs(gap[i])*1000 > .25*rate+eps]
    # The decks can agree with each other while both miss the same tick.
    # Keep absolute, cross-deck and missing observations disjoint in the report.
    def off_clock(side):
        return sorted(i for i, dt in side.items() if abs(dt)*1000 > .25*rate+eps)
    us = lambda value: round(value*1.e6/rate, 3)
    def summary(start, end, division=None):
        slots = range(start, end, 1 if division is None else 4)
        found = [i for i in common if i in slots]
        return dict(slots=len(slots), paired=len(found),
                    check_slots=[i for i in suspect if i in slots],
                    above_250us=[i for i in fine if i in slots],
                    max_gap_us=max((us(abs(gap[i])) for i in found), default=None))
    beats = n//4
    bounds = [4*(k*beats//3) for k in range(4)]
    if not project_incoming:
        a_transport = outgoing["rendered_subdivisions"]["tail"].get("transport")
        b_transport = incoming["rendered_subdivisions"]["head"].get("transport")
        if a_transport and b_transport:
            from .attack_displacement import paired_residuals
            scope["transport"] = paired_residuals(a_transport, b_transport, rate)
        if any("audition" in warp["rendered_subdivisions"][role] for warp, role in
               ((outgoing, "tail"), (incoming, "head"))):
            from .onset_programme import pair
            checked = pair(outgoing, incoming, rate)
            if checked:
                scope["dry_readback"] = checked
    return dict(scope, **summary(0, n),
                by_division=[summary(i, n, i) for i in range(4)],
                by_third=[dict(summary(i, j), first_slot=i, end_exclusive=j)
                          for i, j in zip(bounds, bounds[1:])],
                off_clock_250us_a=off_clock(a), off_clock_250us_b=off_clock(b),
                unknown_a=[i for i in range(n) if i not in a],
                unknown_b=[i for i in range(n) if i not in b],
                columns=['slot','outgoing_us','incoming_us','incoming_minus_outgoing_us'],
                offsets_us=[[i,us(a[i]),us(b[i]),us(gap[i])] for i in common])
