"""Pre-stretch, sample-based subdivision observations for the selected cues.

The time map predicts geometry only. Its projection cannot certify the audio
that a stretching backend will actually produce. Never assign empty cells a
transient, relabel syncopation as drift or change an existing source lock.
"""
from contextlib import ExitStack
from math import isfinite
from pathlib import Path

import numpy as np
import soundfile as sf

from .pulse_audit import scan_pulses, _dual_rise
from .pulse_clock import subdivision_guides
from .pulse_edges import refine_observed_edges


def handles(source, start, end, gain):
    """Keep real audio next to the two cuts for boundary measurements."""
    pad = round(source.samplerate*.23)
    def read(i,j):
        source.seek(i)
        return source.read(j-i,dtype='float32',always_2d=True)*gain
    return read(max(0,start-pad),start), read(end,min(source.frames,end+pad))


def _read(f, start, stop):
    f.seek(start)
    pcm = f.read(stop-start, dtype='float32', always_2d=True)
    if len(pcm) != stop-start or not np.isfinite(pcm).all():
        raise ValueError('Invalid input for subdivision preflight')
    return pcm


def _observations(x, y, ticks, rate, meter):
    raw = scan_pulses(x,ticks,rate,beats_per_bar=meter)
    if y is None:
        return raw, [None]*len(raw)
    drum = scan_pulses(y,ticks,rate,beats_per_bar=meter)
    pairs = []
    for i,(a,b) in enumerate(zip(raw,drum)):
        event = _dual_rise(x,y,a,b,0,rate)
        pairs.append(dict(slot=i,guide=a['guide'],frame=a['frame'] if event else None,
                          event=event,reason=event['method'] if event else 'unverified'))
    from .pulse_flanks import recover_outer_hits
    pairs = recover_outer_hits(x,y,pairs,rate)
    pairs = refine_observed_edges(x,y,pairs,rate)
    from .pulse_ramp import recover_gradual
    pairs = recover_gradual(x,y,pairs,rate)
    from .pulse_foreground import recover_foreground
    pairs = recover_foreground(x, y, pairs, rate)
    from .pulse_masked import recover_masked
    pairs = recover_masked(x, y, pairs, rate)
    from .pulse_detail import refine_attacks
    pairs = refine_attacks(x, y, pairs, rate)
    from .pulse_overlap import recover_overlaps
    pairs = recover_overlaps(x, y, pairs, rate)
    from .pulse_direct import verify_coarse
    pairs = verify_coarse(x, y, ticks, rate, meter, pairs)
    from .pulse_underlay import recover_underlay
    pairs = recover_underlay(x, y, pairs, rate)
    from .pulse_sweeps import refine_sweeps
    pairs = refine_sweeps(x, y, pairs, rate)
    from .pulse_reconcile import reconcile
    estimates = []
    pairs = reconcile(x, y, pairs, rate, full=False, source_review=estimates)
    for row, estimate in zip(raw, estimates):
        if estimate["reason"] != "unmeasured":
            row["stereo_candidate"] = estimate
    for row, peer in zip(raw, pairs):
        if not peer.get('event') and peer.get("bass_body"):
            row["bass_body"] = peer["bass_body"]
            if peer.get("secondary_onsets"):
                row["secondary_onsets"] = peer["secondary_onsets"]
    return raw, [p if p['event'] else None for p in pairs]


def _partial_pairs(x, stem, origin, start, end, ticks, rate, meter, *, observations=None):
    """Use only real samples in the intersection with a shorter drum layer.

    The old all-or-nothing chunk check could lose sixteen whole beats for
    a missing pre-roll. Leave uncovered positions on the raw timeline and
    reject insufficient edges without padding or moving an observed onset.
    """
    left, right = max(start, -origin), min(end, stem.frames-origin)
    first, stop = np.searchsorted(ticks, [left, right])
    result = [None]*len(ticks)
    if stop-first < 4:
        return result
    wet = _read(stem, left+origin, right+origin)
    dry = x[left-start:right-start]
    width = 4*((stop-first)//4)
    # A second overlapping window covers up to three trailing partial
    # cells. A shared cell never gets a second vote or a better-of-two pick.
    for begin in sorted({first, stop-width}):
        local, joint = _observations(dry, wet, ticks[begin:begin+width]-left, rate, meter)
        for j, peer in enumerate(joint, start=begin):
            if begin != first and j < first+width:
                continue
            if peer is None:
                record = local[j-begin]
                if observations is not None and record.get("bass_body"):
                    body = record["bass_body"]
                    observations[j]["bass_body"] = dict(body, slot=j, region=body["region"]+left-start)
                    if record.get("secondary_onsets"):
                        observations[j]["secondary_onsets"] = [
                            dict(p, frame=p["frame"]+left-start) for p in record["secondary_onsets"]]
                continue
            result[j] = dict(peer, frame=peer["frame"]+left-start)
            if peer.get("secondary_onsets"):
                result[j]["secondary_onsets"] = [dict(p, frame=p["frame"]+left-start)
                                                for p in peer["secondary_onsets"]]
    return result


def _repeats(f, stem, origin, ticks, measured, rate, meter):
    """Reuse the actual drum evidence and read bounded neighbouring context.

    Each block has eight bars, independent of the smaller analysis chunks.
    Never fill a truncated layer or treat a locally aligned tail as a hit.
    """
    from .pulse_family import trace_bass_families
    width = 8*meter*4
    pad = round(.44*rate)
    out = []
    for first in range(0, len(ticks), width):
        part = measured[first:first+width]
        if len(part) <= 8*meter or not any(p.get("bass_body") for p in part):
            continue
        lo = max(0, -origin, int(ticks[first])-pad)
        hi = min(f.frames, stem.frames-origin, int(ticks[first+len(part)-1])+pad)
        if lo > ticks[first] or hi <= ticks[first+len(part)-1]:
            continue
        x = _read(f, lo, hi)
        y = _read(stem, lo+origin, hi+origin)
        local = []
        for j, p in enumerate(part):
            q = dict(p, slot=j, guide=p["guide"]-lo)
            if p.get("frame") is not None:
                q["frame"] = p["frame"]-lo
            if p.get("bass_body"):
                detail = p["bass_body"]
                q["bass_body"] = dict(detail, region=detail["region"]-lo)
            local.append(q)
        found = trace_bass_families(x, y, local, rate, beats_per_bar=meter)
        for group in found["families"]:
            summary = group["drift"]
            if summary:
                summary = dict(summary, first=summary["first"]+first, last=summary["last"]+first)
            out.append(dict(seed=group["seed_slot"]+first, drift=summary,
                            references=[j+first for j in group["references"]],
                            cells=[[first+p["slot"], p["status"], p.get("source_offset"),
                                    p.get("layer_offset"), p.get("carrier_hz")]
                                   for p in group["positions"]]))
    return out


def _role(f, stem, origin, ticks, target, anchors, context, rate, meter, *, review_attacks=False):
    before,after = context
    pad = round(rate*.225)
    rows = []
    chunks = []
    available = []
    partial = []
    unresolved_bass = []
    pulse_evidence, source_only, other_hits = [], [], []
    # Keep working buffers bounded, including long transitions at 96 kHz.
    for j in range(0,len(ticks),64):
        part = ticks[j:j+64]
        start = max(-len(before), int(part[0])-pad)
        end = min(f.frames+len(after), int(part[-1])+pad)
        parts = [_read(f,max(0,start),min(f.frames,end))]
        if start < 0:
            parts.insert(0,before[start:])
        if end > f.frames:
            parts.append(after[:end-f.frames])
        x = np.concatenate(parts) if len(parts)>1 else parts[0]
        y = None
        if stem is not None and start+origin>=0 and end+origin<=stem.frames:
            y = _read(stem,start+origin,end+origin)
        available.append(y is not None)
        if review_attacks:
            from .attack_programme import review_chunk
            chunks.append(review_chunk(x, y, part-start, rate, meter,
                                       first_slot=j, start=start, stop=f.frames))
        observed, peers = _observations(x,y,part-start,rate,meter)
        if stem is not None and y is None:
            peers = _partial_pairs(x, stem, origin, start, end, part, rate, meter,
                                   observations=observed)
            partial.append(dict(first_slot=j, supported=sum(v is not None for v in peers)))
        # A separate stereo search may identify another instrument where
        # the drum test could not certify a hit. It never changes 'cells'.
        from .pulse_spatial import source_fronts
        mask = np.array([peer is None for peer in peers])
        if np.any(mask):
            # Reuse the full-resolution stereo pass where it covered the
            # original interval. A partial stem has a different origin, so
            # search the complete source window again in that case.
            need = mask & np.array(["stereo_candidate" not in p for p in observed])
            extra = source_fronts(x, part-start, rate, mask=need) if any(need) else ()
            for j_local in np.flatnonzero(mask):
                hyp = extra[j_local] if need[j_local] else observed[j_local]["stereo_candidate"]
                if hyp.get("frame") is None:
                    continue
                at = start+int(hyp["frame"])
                if not 0 <= at < f.frames:
                    continue
                slot = j+hyp["slot"]
                value = np.interp(at,*anchors)
                source_only.append([slot,at,hyp["reason"],
                                    round((value-int(target[slot]))*1e6/rate,3)])
        for u, peer in zip(observed,peers):
            slot = len(rows)
            body = None
            if peer is None and u.get("bass_body"):
                detail = u["bass_body"]
                body = dict(detail, slot=slot, region=detail["region"]+start)
                unresolved_bass.append(body)
            for extra in (peer or u).get("secondary_onsets", ()):
                other = start+extra["frame"]
                if 0 <= other < f.frames:
                    other_hits.append([slot, other, extra["source_method"],
                                       round((np.interp(other, *anchors)-int(target[slot]))*1e6/rate, 3)])
            at = (peer or u).get('frame')
            frame = None if at is None else start+int(at)
            # A front before a trim is diagnostically important but cannot
            # appear on this deck. Do not clamp it to zero.
            reason = (peer or u)['reason']
            if frame is not None and not 0<=frame<f.frames:
                reason = 'outside_clip'
                peer = None
            predicted = None
            pulse_evidence.append(dict(slot=slot, guide=int(ticks[slot]),
                                       frame=frame if peer else None,
                                       event=peer.get("event") if peer else None,
                                       bass_body=body if reason!="outside_clip" else None))
            if peer:
                value = np.interp(frame,*anchors)
                predicted = round((value-int(target[slot]))*1e6/rate,3)
            rows.append([int(ticks[slot]),frame,reason,bool(peer),predicted])
    repeats = (_repeats(f, stem, origin, ticks, pulse_evidence, rate, meter)
               if stem is not None and unresolved_bass else [])
    from .attack_displacement import exact_projection
    result = dict(exact_phase=exact_projection(rows, target, anchors),
                columns=['guide_frame','observed_frame','kind','two_signal_support',
                         'projected_offset_us'], cells=rows, stem_chunks=available,
                partial_stem_chunks=partial, bass_bodies_without_front=unresolved_bass,
                advisory=dict(stereo_only_columns=["slot","source_frame","kind","projected_us"],
                              stereo_only=source_only,
                              additional_columns=["slot","source_frame","kind","projected_us"],
                              additional=other_hits,
                              phase_columns=["slot","state","source_offset","layer_offset","carrier_hz"],
                              repeated_bass=repeats, scope="No new attacks or locks"),
                target_frames=target.tolist(),
                supported_per_division=[sum(p[3] for p in rows[i::4]) for i in range(4)],
                no_raw_rise_per_division=[sum(p[1] is None for p in rows[i::4]) for i in range(4)],
                check_projected_slots=[i for i,p in enumerate(rows) if p[4] is not None and abs(p[4])>3000])
    if review_attacks:
        from .attack_programme import review_summary
        result["advisory"]["audition"] = review_summary(chunks, rows, target, anchors, rate)
    return result


def _profile_geometry(section, q, rate, meter, role, record):
    """Expose non-binding clock and spacing diagnostics before any stretch."""
    from .review_stretch import check_observed_spacing
    from .pulse_bar_clock import context_bar_clock
    marks = [dict(slot=i, frame=row[1] if row[3] else None)
             for i, row in enumerate(section["cells"])]
    spacing = check_observed_spacing(marks, section["target_frames"], rate)
    section["review_spacing"] = dict(spacing, advisory_only=True)
    if not record or record.get("beats") is None or record.get("downbeats") is None:
        return
    try:
        comparison = context_bar_clock(record["beats"], record["downbeats"], q, rate,
                                       role=role, beats_per_bar=meter)
    except (TypeError, ValueError, OverflowError) as exc:
        section["bar_support"] = dict(advisory_only=True, status="unavailable", reason=str(exc))
        return
    better = comparison["supported_interiors"] > comparison["previous_supported_interiors"]
    trial = comparison.pop("quarter_frames")
    section["bar_support"] = dict(
        comparison, advisory_only=True, status="remeasure" if better else "no_improvement",
        proposed_source_frames=trial if better else None, audio_checked=False,
    )


def source_cells(path, warp, evidence, shared_beats, rate, *, context=None, beats_per_bar=4,
                 output_clocks=None, record=None):
    """Scan each quarter, 1/4, 1/2 and 3/4 of it. No tempo or audio edits."""
    if not shared_beats or not 16000<=rate<=192000 or beats_per_bar not in (3,4):
        return {}
    anchors = tuple(np.array([z[k] for z in warp['anchors']],dtype=np.int64)
                    for k in ('source_frame','output_frame'))
    if any(len(q)<2 or np.any(np.diff(q)<=0) for q in anchors):
        raise ValueError('Invalid interpolation anchors for source subdivision audit')
    first = round(warp['trim_start_seconds']*rate)
    result = dict(rate=rate,beats_per_bar=beats_per_bar,divisions=4,trim_start_frame=first,
                  scope='prepared input samples, estimates only; no inferred hit, no mix approval',
                  roles={})
    if context is None:
        context = (np.empty((0,2),np.float32),)*2
    with sf.SoundFile(path) as f:
        if f.samplerate!=rate or f.channels!=2 or anchors[0][0]!=0 or anchors[0][-1]!=f.frames:
            raise ValueError('Subdivision clock does not describe the prepared PCM')
        for role,beats in shared_beats.items():
            mapping = warp['input_output_beat_mapping'].get(role) or []
            if len(mapping)!=beats+1 or not beats:
                continue
            q = np.array([round(p['source_seconds']*rate)-first for p in mapping],dtype=np.int64)
            u = np.array([round(p['output_seconds']*rate) for p in mapping],dtype=np.int64)
            if q[0]<0 or q[-1]>f.frames or np.min(np.diff(q))<4 or np.min(np.diff(u))<4:
                result['roles'][role] = {'unavailable':'clock outside prepared interval'}
                continue
            ticks = subdivision_guides(q, origin_frame=first)
            if np.min(np.diff(ticks))<rate*.06:
                result['roles'][role] = {'unavailable':'subdivision spacing below 60 ms'}
                continue
            # The render path may use a varying tempo *within* this beat.
            # Linear interpolation is correct only for a quarter-only map.
            target = subdivision_guides(u)
            kind = "quarter_interpolation"
            controls = (output_clocks or {}).get(role)
            if controls is not None:
                clock = np.asarray(controls)
                if (clock.shape != (4*beats+1,) or clock.dtype.kind not in "iu" or
                        not np.array_equal(clock[::4],u-u[0]) or
                        not np.all(clock[1:]>clock[:-1])):
                    result['roles'][role] = {'unavailable':'inconsistent shared subdivision clock'}
                    continue
                target = clock[:-1].astype(np.int64)+u[0]
                kind = "shared_phase"
            layer = (evidence or {}).get(role) or {}
            stem_origin = float(layer.get('source_start_seconds',0.))*rate
            stem, origin = None, 0
            with ExitStack() as stack:
                if (layer.get('path') and isfinite(stem_origin) and
                    abs(stem_origin-round(stem_origin))<=1.e-6 and
                    Path(layer['path']).resolve()!=Path(path).resolve()):
                    candidate = stack.enter_context(sf.SoundFile(layer['path']))
                    if candidate.samplerate==rate and candidate.channels==2:
                        stem, origin = candidate, first-round(stem_origin)
                review = record and record.get("review_attacks") is True
                result['roles'][role] = _role(f,stem,origin,ticks,target,
                                              anchors,context,rate,beats_per_bar,
                                              **({"review_attacks": True} if review else {}))
                section = result["roles"][role]
                section["clock"] = kind
                _profile_geometry(section, q+first, rate, beats_per_bar, role, record)
    return result
