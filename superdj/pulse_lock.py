"""Close small demonstrated subdivision errors on a prepared rolling deck.

The original source, the quarter clock and unverified positions never move.
Only the existing pitch-preserving integer-translation primitive may be used.
A candidate is kept only after re-reading the actual rendered files.
"""
from collections import Counter

import numpy as np
import soundfile as sf

from .attack_candidate import native_candidate_state, observation_key, pcm_front_error
from .pulse_transfer import observe_deck
from .sample_locked_deck import lock_attack_samples
from .verified_integer_timing import _translated


def _selections(clip, rate):
    if clip.get('creative_warp') or clip.get('human_reviewed'):
        return []
    warp = clip.get('warp') or {}
    report = warp.get('source_subdivisions') or {}
    if report.get('rate')!=rate or report.get('divisions')!=4:
        return []
    result = []
    for role, part in report.get('roles',{}).items():
        if part.get('clock')!='shared_phase':
            continue
        observed = warp.get('rendered_subdivisions',{}).get(role) or {}
        ticks = part['target_frames']
        for i, current, offset, _, dual, corr, margin in observed.get('measured',[]):
            if not (i%4 and dual and .985<=corr<=1.000001 and margin>=.05):
                continue
            guide, frame, method, peer, projection = part['cells'][i]
            if (not peer or frame is None or method not in
                    ('digital_start','causal_edge','joint_break','verified_ramp')):
                continue
            # Keep native swing and ambiguous envelope peaks out of the
            # correction path. A projection by itself is never sufficient.
            if (abs(frame-guide)>.00035*rate or projection is None
                    or not np.isfinite(projection) or abs(projection)>350):
                continue
            target = ticks[i]
            if (current-target!=offset or not 0<abs(offset)<=.003*rate):
                continue
            right = ticks[i+1] if i+1<len(ticks) else (
                round(warp['input_output_beat_mapping'][role][-1]['output_seconds']*rate))
            width = min(round(.065*rate), (target-ticks[i-1])//2, (right-target)//2)
            if width-abs(offset)<round(.054*rate):
                continue
            start, end = target-width, target+width
            if start<0 or end>clip['output_frames']:
                continue
            result.append(dict(role=role, slot=i, start=start, end=end, target=target,
                               shift=offset, before_us=offset*1.e6/rate, method=method))
    result.sort(key=lambda event:event['start'])
    if any(a['end']>b['start'] for a,b in zip(result,result[1:])):
        return []
    return result


def _read(f, start, length):
    f.seek(start)
    x = f.read(length,dtype='float32',always_2d=True)
    if len(x)!=length or not np.isfinite(x).all():
        raise ValueError('Invalid subdivision PCM')
    return x


def _write(f, start, x):
    f.seek(start)
    f.write(x)
    if not np.array_equal(_read(f,start,len(x)),x):
        raise ValueError('Subdivision PCM did not survive readback')


def _retain(old, new, changes):
    todo = {(c['role'],c['slot']) for c in changes}
    for role, before in old.items():
        improved = {p[0]:p[2] for p in new.get(role,{}).get('measured',[])}
        for i, _, offset, *_ in before.get('measured',[]):
            if i not in improved:
                return False
            if (role,i) in todo:
                if improved[i]!=0:
                    return False
                todo.remove((role,i))
            elif improved[i]!=offset:
                return False
    return not todo


def _same_quarters(warp, before, after):
    if not native_candidate_state(warp,after)['native_candidate_eligible']:
        return False
    if after['maximum_measured_drift_seconds']>before['maximum_measured_drift_seconds']+1.e-12:
        return False
    def fingerprint(p):
        return (observation_key(p), p.get('expected_output_frame'),pcm_front_error(p),
                p.get('observed_seconds'),p.get('grid_output_seconds'),p['delay_seconds'])
    return Counter(map(fingerprint,before['measured'])) == Counter(map(fingerprint,after['measured']))


def refine_interior(clip, source_path, rate, audit_deck):
    """One bounded attempt with rollback on missing, changed or late evidence."""
    changes = _selections(clip,rate)
    if not changes:
        return
    warp = clip['warp']
    native = warp.get('post_render_transient_audit') or {}
    before = native.get('final') or {}
    if (not before.get('measured') or not warp.get('source_kick_alignment')
            or not native_candidate_state(warp,before)['native_candidate_eligible']):
        return
    paths = [clip[k] for k in ('audio_path','aligned_vocal_path') if clip.get(k)]
    if len(paths)!=len(set(paths)) or str(source_path) in set(map(str,paths)):
        raise ValueError('Reference, deck and foreground must be separate')
    snapshots = []
    committed = False
    guard = round(.017*rate)
    try:
        for change in changes:
            start,end = change['start'],change['end']
            middle = change['target']-start
            obs = middle+change['shift']
            for index,path in enumerate(paths):
                with sf.SoundFile(path,'r+') as f:
                    if (f.samplerate,f.channels,f.frames,f.subtype)!=(rate,2,clip['output_frames'],'FLOAT'):
                        return
                    x = _read(f,start,end-start)
                    if not index:
                        moved,joins = lock_attack_samples(
                            x,rate,[(obs,middle)],maximum_shift_seconds=.003)
                        change['joins_relative_to_start'] = joins
                    else:
                        moved = _translated(x,joins)
                    if (not np.isfinite(moved).all() or np.max(np.abs(moved))>=1.
                            or not np.array_equal(moved[middle-guard:middle+guard],x[obs-guard:obs+guard])
                            or not np.array_equal(moved[:guard],x[:guard])
                            or not np.array_equal(moved[-guard:],x[-guard:])):
                        return
                    snapshots.append((path,start,x))
                    _write(f,start,moved)
        observed = observe_deck(source_path,clip['audio_path'],warp['source_subdivisions'],rate)
        if not _retain(warp['rendered_subdivisions'],observed,changes):
            return
        checked = audit_deck(clip['audio_path'],warp,rate)
        if not _same_quarters(warp,before,checked):
            return
        native['final'] = checked
        warp['post_render_kick_audit'] = native
        warp['rendered_subdivisions'] = observed
        warp['verified_interior_translations'] = dict(
            events=changes, unchanged_quarter_observations=True, foreground_aligned=len(paths)>1,
            source_clock_changed=False, combined_wave_checked=False)
        committed = True
    finally:
        if not committed:
            for path,start,x in reversed(snapshots):
                with sf.SoundFile(path,'r+') as f:
                    _write(f,start,x)
