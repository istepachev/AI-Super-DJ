"""Retain the original samples of independently observed bass figures."""
import numpy as np
import soundfile as sf

from .attack_candidate import native_candidate_state


def preserve_measured_bass_bodies(output, source, warp, rate, gain, audit):
    failed = {(point['role'], point['beat']) for point in audit['measured']
              if point.get('witness_only') and point.get('view', '').startswith('native_estimate_')
              and abs(point['delay_seconds']) > .003}
    for role in native_candidate_state(warp, audit)['roles'].values():
        failed.update((name, beat) for name, beat, view in role['missing_required_views']
                      if view.startswith('native_estimate_'))
    if not failed:
        return []
    prefix, suffix, fade = (round(value*rate) for value in (.055, .100, .015))
    count = prefix + suffix
    crossfade = .5 - .5*np.cos(np.linspace(0, np.pi, fade))
    window = np.ones((count, 1))
    window[:fade, 0] = crossfade
    window[-fade:, 0] = crossfade[::-1]
    references = warp['source_kick_alignment']
    protected = [round(event['output_seconds']*rate) for view in references.values() for event in view['events']]
    restored = []
    with sf.SoundFile(source) as native, sf.SoundFile(output, 'r+') as deck:
        if (native.samplerate, deck.samplerate, native.channels, deck.channels) != (rate, rate, 2, 2):
            raise ValueError('Native bass preservation requires the same stereo deck sample rate')
        for role, view in references.items():
            for event in view.get('native_estimate_witnesses', {}).get('events', []):
                beat = event['beat']
                if (role, beat) not in failed:
                    continue
                known = event['source_witness']
                if not all(known[field]['native_unique'] for field in
                           ('native_mixture_reference', 'native_estimated_percussion_reference')):
                    continue
                dest = round(event['output_seconds']*rate)
                origin = round(event['source_seconds']*rate)
                if (any(abs(dest-event_frame) < count for event_frame in protected)
                        or min(dest, origin) < prefix or dest+suffix > deck.frames
                        or origin+suffix > native.frames):
                    continue
                native.seek(origin-prefix)
                waveform = (native.read(count, dtype='float32', always_2d=True)*gain).astype(np.float32)
                deck.seek(dest-prefix)
                before = deck.read(count, dtype='float32', always_2d=True)
                corrected = (before*(1-window) + waveform*window).astype(np.float32)
                deck.seek(dest-prefix)
                deck.write(corrected)
                deck.seek(dest-prefix+fade)
                actual = deck.read(count-2*fade, dtype='float32', always_2d=True)
                if not np.array_equal(actual, waveform[fade:-fade]):
                    raise ValueError('Native bass samples failed readback')
                restored.append({'role': role, 'beat': beat, 'source_frame': origin, 'output_frame': dest})
                protected.append(dest)
    return restored
