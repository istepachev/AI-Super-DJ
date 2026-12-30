"""Evaluate the initial frequency handoff before any rescue or master.

Only the two decks, their built-in grid, and (optionally) their foreground
estimates enter this stress test. It is not a rendering policy. In particular,
a predicted obstruction should prioritise a real check, never delete a song.
"""
from __future__ import annotations

import math
from numbers import Real

import numpy as np

from . import mixing, onset_review, onset_route, onset_safeguard


def _stereo(sample, frames):
    if (not isinstance(sample, np.ndarray) or sample.dtype.kind != "f"
            or sample.shape != (frames, 2) or not np.isfinite(sample).all()):
        raise ValueError("Expected finite stereo audio of the full deck length")


def _power(track, block):
    return np.mean(np.square(track[:len(track)//block*block].reshape(
        len(track)//block, -1)), axis=1)


def tail_window(a, b, va, vb, rate):
    """Test support for a single sustained late voice over an instrumental entry."""
    block = round(.055*rate)
    count = len(a)//block
    if count < 12:
        return None
    x, y, ma, mb = (_power(track, block) for track in (va, vb, a, b))
    outgoing = (x > 10**-4.1) & (x > .10*ma)
    incoming = (y > 10**-4.5) & (y > .034*mb)
    if (outgoing[count//2:].sum() < 3 or incoming[int(.35*count):].any()
            or incoming.sum() > 1 or (outgoing & incoming).any()):
        return None
    end = float(np.flatnonzero(outgoing)[-1])*block/rate
    return min(.38, max(.16, .33*(len(a)/rate-end)))


def check_retention(retention):
    if (isinstance(retention, bool) or not isinstance(retention, Real)
            or not math.isfinite(retention) or not 0. <= retention <= 1.):
        raise ValueError("Retention should be a fraction")


def probe(a, b, output, rate, *, voices=None, retention=.68):
    """Make an in-memory provisional sum. No gain, limiter or saved mix is read."""
    if type(rate) is not int or not 32000 <= rate <= 192000:
        raise ValueError("Invalid sample rate")
    check_retention(retention)
    stamps = [onset_route._integer(t) for t in output]
    if (len(stamps) < 5 or (len(stamps)-1) % 4 or stamps[0] != 0
            or any(t >= u for t, u in zip(stamps, stamps[1:]))):
        raise ValueError("Need four divisions per beat and a closing edge")
    n = stamps[-1]
    beats = (len(stamps)-1)//4
    _stereo(a, n)
    _stereo(b, n)
    va = vb = taper = None
    if voices is not None:
        va, vb = voices
        _stereo(va, n)
        _stereo(vb, n)
        if retention:
            taper = tail_window(a, b, va, vb, rate)
    phase = np.interp(np.arange(n), stamps, np.arange(len(stamps))*.25)/beats
    phase[-1] = 1.
    mixed, controls = mixing.blend(a, b, rate, style="zhilin", beats=beats,
                                   beat_phase=phase, vocal_out=va, vocal_in=vb)
    if taper is not None:
        curves, _ = mixing.envelopes(n, beats, beat_phase=phase, style="zhilin")
        handoff = 1.-curves["mid_out"].reshape(-1, 1)
        remaining = (n-1.-np.arange(n))/rate
        tail = mixing.smooth(np.clip(remaining/taper, 0., 1.))[:, None]
        mixed += (va*handoff*tail*retention).astype("float32")
    _stereo(mixed, n)
    entry = max(np.max(abs(mixed[0]-a[0])), np.max(abs(mixed[-1]-b[-1])))
    if entry >= .000025:
        raise ValueError("Predicted boundary changed")
    return mixed, dict(advisory_only=True, cleared=False, playback_changed=False,
                       foreground=voices is not None, retention=retention if taper else 0.,
                       taper=taper, balanced=bool(controls["adaptive_mid_energy"]["applied"]),
                       profile=controls["profile_sha256"], beats=beats)


def compare(clock, original, proposed, *, required):
    """Veto an apparent improvement relying on loss of evidence.

    'master' in the underlying three-link format means the provisional sum
    here. Never expose a successful probe as proof of the actual master.
    """
    result = onset_safeguard.review(clock, original, proposed, mastered=True)
    flags = []
    for item in result["regressions"]:
        link = item["link"].replace(".master", ".probe")
        flags.append(dict(item, link=link))
    if set(required) != {"a", "b"}:
        raise ValueError("Declare the edited contact list for each side")
    for s in "ab":
        spec = clock[s]
        rows = onset_route.clock(spec["cells"], spec["source_frames"], spec["output_frames"])
        chosen = [onset_route._integer(z) for z in required[s]]
        if len(set(chosen)) != len(chosen):
            raise ValueError("Duplicate edited contact")
        for i in chosen:
            if not 0 <= i < len(rows) or rows[i]["status"] != "measured":
                raise ValueError("Edited contact outside eligible events")
            check = onset_review.describe(rows[i], proposed[s][i], spec["rate"], i in spec["pins"])
            if check["verdict"] != "within_250us":
                reason = check["verdict"].replace("master", "probe")
                flags.append(dict(link=s+".edit", slot=i, reason=reason))
    return dict(schema="handoff-probe-v1", advisory_only=True, cleared=False,
                playback_changed=False, master_checked=False, concerns=flags)
