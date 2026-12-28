"""Close residual early/late errors in a measured deck before checking a pair."""
from collections import Counter, defaultdict

import numpy as np
import soundfile as sf

from .attack_candidate import native_candidate_state, observation_key, pcm_front_error
from .sample_locked_deck import lock_attack_samples


def _proposals(audit, rate):
    """Choose one integer translation for the same attack in every channel."""
    groups = defaultdict(list)
    for p in audit['measured']:
        if not p.get('witness_only'):
            groups[p['role'], p['beat']].append(p)
    for (role, beat), points in groups.items():
        primary = [p for p in points if p['view'] == 'primary']
        if len(primary) != 1:
            continue
        delays = [round(p['delay_seconds']*rate) for p in points]
        sample = [pcm_front_error(p) for p in points if p['view'] == 'pcm_initial_front']
        if not sample and max(map(abs, delays)) <= .0015*rate:
            continue
        if sample:
            if len(sample) != 1 or sample[0] is None:
                continue
            shift = sample[0]
        else:
            shift = round(primary[0]['delay_seconds']*rate)
        # Never centre a bass body by moving an already aligned leading edge.
        if not shift or abs(shift) > .003*rate:
            continue
        if max(abs(x-shift) for x in delays) >= max(map(abs, delays)):
            continue
        centre = round(primary[0]['grid_output_seconds']*rate)
        yield dict(role=role, beat=beat, target=centre, shift=shift)


def _translated(before, joins):
    """Replay the same integer offsets and cosine joins on a foreground stem."""
    output = before.copy()
    cursor = 0
    for join in joins:
        start, end = join['start_frame'], join['end_frame']
        a, b = join['left_offset_frames'], join['right_offset_frames']
        weight = (1 - np.cos(np.linspace(0, np.pi, end-start)))[:, None]/2
        output[cursor:start] = before[cursor+a:start+a]
        output[start:end] = before[start+a:end+a]*(1-weight) + before[start+b:end+b]*weight
        cursor = end
    return output


def _retained(before, after, rate):
    # A missing or ambiguous observation disqualifies its whole attack. A
    # second pass can still retain unrelated, independently confirmed beats.
    missing = Counter(map(observation_key, before['measured'])) - Counter(map(observation_key, after['measured']))
    rejected = {key[:2] for key in missing}
    old = {observation_key(p): p for p in before['measured']}
    improved = set()
    for p in after['measured']:
        key = (p['role'], p['beat'])
        prior = old.get(observation_key(p))
        if abs(p['delay_seconds']) > before['maximum_measured_drift_seconds'] + 1e-12:
            rejected.add(key)
        if not prior:
            continue
        err = pcm_front_error(prior)
        if err is not None:
            measured = pcm_front_error(p)
            if (measured is None or abs(measured) > abs(err) or
                    p['expected_output_frame'] != prior['expected_output_frame']):
                rejected.add(key)
        if p['view'] in ('primary', 'initial_front', 'pcm_initial_front'):
            if abs(p['delay_seconds']) > abs(prior['delay_seconds']) + .5/rate:
                rejected.add(key)
            if abs(p['delay_seconds']) < abs(prior['delay_seconds']) - .5/rate:
                improved.add(key)
    return improved - rejected, rejected


def tighten_deck(clip, rate, auditor):
    """Retain a candidate only after full, independent remeasurement of the PCM."""
    warp = clip.get('warp') or {}
    report = warp.get('post_render_transient_audit') or {}
    original = report.get('final') or {}
    if not original.get('measured') or not warp.get('source_kick_alignment'):
        return
    proposed = sorted(_proposals(original, rate), key=lambda p: p['target'])
    if not proposed:
        return
    keep = _trial(clip, rate, auditor, proposed)
    if keep:
        subset = [p for p in proposed if (p['role'], p['beat']) in keep]
        if len(subset) < len(proposed):
            _trial(clip, rate, auditor, subset)


def _trial(clip, rate, auditor, proposed):
    warp = clip['warp']
    report = warp['post_render_transient_audit']
    original = report['final']
    radius = round(.16*rate)
    paths = [clip[k] for k in ('audio_path', 'aligned_vocal_path') if clip.get(k)]
    backups, changes = [], []
    committed = False
    try:
        for proposal in proposed:
            start = proposal['target']-radius
            if start < 0 or start+2*radius > clip['output_frames'] or (changes and start < changes[-1]['end']):
                continue
            shift = proposal['shift']
            joins = None
            for path in paths:
                with sf.SoundFile(path, 'r+') as stream:
                    if (stream.samplerate, stream.channels, stream.subtype) != (rate, 2, 'FLOAT'):
                        return
                    stream.seek(start)
                    before = stream.read(2*radius, dtype='float32', always_2d=True)
                    if len(before) != 2*radius:
                        return
                    if joins is None:
                        moved, joins = lock_attack_samples(before, rate, [(radius+shift, radius)],
                                                           maximum_shift_seconds=.003)
                    else:
                        moved = _translated(before, joins)
                    if not np.isfinite(moved).all() or np.max(np.abs(moved)) >= 1:
                        return
                    backups.append((path, start, before))
                    stream.seek(start)
                    stream.write(moved)
                    stream.seek(start)
                    if not np.array_equal(stream.read(len(moved), dtype='float32', always_2d=True), moved):
                        raise ValueError('Translated attack PCM did not survive write/readback')
            changes.append(dict(proposal, start=start, end=start+2*radius, joins=joins))
        if not changes:
            return
        verified = auditor(clip['audio_path'], warp, rate)
        keys = {(p['role'], p['beat']) for p in changes}
        improved, rejected = _retained(original, verified, rate)
        if rejected or not keys <= improved:
            return improved & keys
        if not native_candidate_state(warp, verified)['native_candidate_eligible']:
            return
        if verified['maximum_measured_drift_seconds'] > original['maximum_measured_drift_seconds'] + 1e-12:
            return
        report.update(final=verified, all_interior_attacks_within_tolerance=bool(
            verified['all_interior_beats_verified'] and verified['maximum_measured_drift_seconds'] <= .003))
        warp['post_render_kick_audit'] = report
        warp['verified_integer_translations'] = dict(events=changes, source_clock_changed=False,
            earlier_maximum_seconds=original['maximum_measured_drift_seconds'],
            final_maximum_seconds=verified['maximum_measured_drift_seconds'], foreground_aligned=len(paths)>1)
        committed = True
    finally:
        if not committed:
            for path, start, before in reversed(backups):
                with sf.SoundFile(path, 'r+') as stream:
                    stream.seek(start)
                    stream.write(before)
                    stream.seek(start)
                    if not np.array_equal(stream.read(len(before), dtype='float32', always_2d=True), before):
                        raise ValueError('Could not restore pre-correction PCM')
