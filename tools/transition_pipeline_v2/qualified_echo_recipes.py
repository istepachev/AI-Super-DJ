"""Exact reviewed recipes 02, 03 and 04; in-memory operations, no producer.

These are not the native `echo_bridge` recipe. The underlying two timed
decks and their ordinary Zhilin frequency envelopes are preserved; the
explicit wet effect is additional. Original acoustic/quality checks are
separate and must all execute before reporting a pass.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt, resample_poly

from superdj.mixing import split_bands
from superdj.percussion import verification_components
from superdj.transition_quality import _power, _longest
try:from .rhythm_loop_effect import wet_percussion_loop
except ImportError:from rhythm_loop_effect import wet_percussion_loop


FREQUENCY = 'qualified_frequency_echo'
LOOP = 'qualified_percussion_loop_echo'
VOCAL = 'qualified_foreground_vocal_echo'
METHODS = (FREQUENCY, LOOP, VOCAL)
CONTRACT_VERSION = 1
BEATS = 32
BARS = 8


def ramp(phase, lo, hi):
    t=np.clip((phase-lo)/(hi-lo),0,1);return (t*t*(3-2*t))[:,None]


def _capture_taps(source, phase, clock, sample_rate, *, at_fraction, band, decay, amplitude, release):
    """Finite six-tap, windowed high-mid capture from the approved controls."""
    n=len(source);cap=round(2*60/clock['end_bpm']*sample_rate);delay=round(.5*60/clock['end_bpm']*sample_rate)
    at=int(at_fraction*n)
    capture=sosfiltfilt(butter(3,band,'bandpass',fs=sample_rate,output='sos'),source[at:at+cap],axis=0).astype(np.float32)
    capture*=np.sin(np.linspace(0,np.pi,len(capture)))[:,None]
    wet=np.zeros((n,2),np.float32)
    for k in range(1,7):
        first=at+k*delay;end=min(n,first+len(capture))
        if first<end:wet[first:end]+=capture[:end-first]*decay**(k-1)
    return (wet*amplitude*(1-ramp(phase,*release))).astype(np.float32)


def frequency_tail(source, phase, clock, sample_rate):
    return _capture_taps(source,phase,clock,sample_rate,at_fraction=.70,band=[1800,6200],decay=.60,amplitude=.30,release=(.88,1.))


def vocal_tail(source, phase, clock, sample_rate):
    return _capture_taps(source,phase,clock,sample_rate,at_fraction=.27,band=[1750,6500],decay=.55,amplitude=.32,release=(.43,.56))


def route_voice(source, gains, side, sample_rate):
    return sum(x*gains[k+'_'+side] for x,k in zip(split_bands(source,sample_rate),('bass','mid','high'))).astype(np.float32)


def audit_actual_routed_vocals(mixed, vocal_out, vocal_in, sample_rate):
    """Exactly the original audit with unity gains and no duplicate attenuation.

    The control scripts fed pre-routed estimates into audit_vocals using a
    temporary unity `recorded_envelopes` patch. Here the equivalent arithmetic
    is scoped to the supplied components; no global function is monkeypatched.
    """
    divisor=max(1,sample_rate//4000)
    a,b=[resample_poly(x,1,divisor,axis=0) for x in (vocal_out,vocal_in)]
    step=round(sample_rate/divisor*.5)
    pa,pb=_power(a,step),_power(b,step);pm=_power(resample_poly(mixed,1,divisor,axis=0),step)
    count=min(len(pa),len(pb),len(pm))
    simultaneous=(pa[:count]>np.maximum(pm[:count]*.10,1e-9))&(pb[:count]>np.maximum(pm[:count]*.10,1e-9))
    seconds=_longest(simultaneous)
    return {'passed':seconds<2,'sustained_competing_estimates_seconds':seconds,
        'status':'estimated foreground contribution after the actual handoff gains','absence_certified':False,
        'limitations':'separation leakage and midband gain approximation; not speech recognition'}


def recipe(method, outgoing, incoming, vocal_out, vocal_in, sample_rate, *, phase, clock, gains, loop_packet=None):
    """Return actual source components, voices and wet effect; no gates skipped.

    Call after binding exact timed input, native references, voice estimates
    and loop packet. Preserve equivalent numeric operations of the reviewed
    positive-control scripts, including possible-voice treatment of loop wet.
    """
    A,B,va,vb=outgoing,incoming,vocal_out,vocal_in
    if method not in METHODS:raise ValueError('Unknown reviewed echo recipe')
    loop_proof=None
    if method==VOCAL:
        keepa=1-ramp(phase,.20,.45);keepb=ramp(phase,.55,.80)
        u=(A-va*(1-keepa)).astype(np.float32);v=(B-vb*(1-keepb)).astype(np.float32)
        components=verification_components(u,v,sample_rate,gains,bass_hz=180.)
        outv=route_voice(va*keepa,gains,'out',sample_rate);inv=route_voice(vb*keepb,gains,'in',sample_rate)
        wet=vocal_tail(va,phase,clock,sample_rate);components['tail']+=wet;outv+=wet
    else:
        components=verification_components(A,B,sample_rate,gains,bass_hz=180.)
        if method==LOOP:
            if loop_packet is None:raise ValueError('Requires verified native source percussion packet')
            wet,loop_proof=wet_percussion_loop(loop_packet['source'],source_origin_frame=loop_packet['source_origin_frame'],
                source_frames=loop_packet['source_frames'],known_beats=set(loop_packet['known_beats']),
                target_frames=clock['beat_output_frames'],sample_rate=sample_rate)
            wet+=frequency_tail(wet,phase,clock,sample_rate)
        else:wet=frequency_tail(A,phase,clock,sample_rate)
        components['tail']=components['tail']+wet
        outv=route_voice(va,gains,'out',sample_rate)+(wet if method==LOOP else frequency_tail(va,phase,clock,sample_rate))
        inv=route_voice(vb,gains,'in',sample_rate)
    mixed=components['tail']+components['head']
    return {'mixed':mixed,'components':components,'out_voice':outv,'in_voice':inv,'wet':wet,
        'loop_proof':loop_proof,'wet_as_possible_voice_conservative':method==LOOP}
