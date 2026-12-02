"""Explicit pitch-changing, deterministic attack-anchor varispeed.

The ordinary pitch-preserving engine is untouched. This is an advanced,
opt-in rendering alternative: a piecewise sample-coordinate map with
zero-phase anti-alias interpolation, not a pitch-preserving stretch. Actual
PCM attack/energy/vocal/continuity gates remain mandatory after rendering.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math

import numpy as np
try:
    from .attack_timing_exact import IntegerFrameMap
except ImportError: # Existing isolated trial scripts insert the tool directory.
    from attack_timing_exact import IntegerFrameMap


@dataclass(frozen=True)
class VarispeedPlan:
    frame_map: IntegerFrameMap
    sample_rate: int
    minimum_rate: float
    maximum_rate: float
    cutoff_nyquist_fraction: float

    @property
    def output_frames(self):
        return self.frame_map.output[-1]

    def report(self):
        return dict(method='piecewise exact rational inverse sample map; symmetric Kaiser-windowed sinc interpolation',
                    explicit_pitch_changing_recipe=True, pitch_preserved=False,
                    sample_rate=self.sample_rate, source_frames=self.frame_map.source[-1],
                    output_frames=self.output_frames, keyframe_count=len(self.frame_map.source),
                    minimum_playback_rate=self.minimum_rate, maximum_playback_rate=self.maximum_rate,
                    minimum_pitch_cents=1200*math.log2(self.minimum_rate),
                    maximum_pitch_cents=1200*math.log2(self.maximum_rate),
                    anti_alias_cutoff_nyquist_fraction=self.cutoff_nyquist_fraction,
                    exact_integer_keyframe_inverse=True,
                    acoustic_alignment_verified=False,
                    scope='sample-coordinate geometry is deterministic; changed waveform still requires stock actual PCM checks')


def make_plan(frame_map, sample_rate, *, explicit_pitch_change=False,
              approved_rate_bounds=(.85, 1.15)):
    if explicit_pitch_change is not True:
        raise ValueError('Varispeed requires explicit permission for pitch change')
    if type(sample_rate) is not int or sample_rate < 8000:
        raise ValueError('Invalid source sample rate')
    if frame_map.source[0] != 0 or frame_map.output[0] != 0:
        raise ValueError('Complete PCM map must begin at sample zero')
    lo, hi = approved_rate_bounds
    if not (math.isfinite(lo) and math.isfinite(hi) and 0 < lo <= 1 <= hi):
        raise ValueError('Invalid explicitly approved rate bounds')
    rates = [Fraction(sb-sa, ob-oa) for sa,sb,oa,ob in
             zip(frame_map.source,frame_map.source[1:],frame_map.output,frame_map.output[1:])]
    minimum, maximum = float(min(rates)), float(max(rates))
    if minimum < lo or maximum > hi:
        raise ValueError('Exact varispeed map exceeds approved playback-rate band')
    # Constant, symmetric worst-rate filter. A variable per-segment filter
    # could itself create a transient at an anchor, so do not switch filters.
    # At compression greater than one reserve a transition band for the FIR.
    # At unity/slower playback there is no decimation anti-alias constraint.
    cutoff = .96/maximum if maximum > 1 else 1.
    return VarispeedPlan(frame_map,sample_rate,minimum,maximum,cutoff)


def inverse_coordinates(plan, first, end):
    """Exact integer quotient/remainder for each requested output sample.

    The quotient and remainder derive from integer frame coordinates of the
    actual segment. Float operations occur only for the fractional interpolation
    kernel, never for the accumulating position or selecting a segment.
    """
    if not 0 <= first <= end <= plan.output_frames:
        raise ValueError('Output block exceeds complete map')
    s=np.asarray(plan.frame_map.source,dtype=np.int64)
    d=np.asarray(plan.frame_map.output,dtype=np.int64)
    ds=np.diff(s);dd=np.diff(d)
    if any(int(a)*int(b)>np.iinfo(np.int64).max for a,b in zip(ds,dd)):
        raise ValueError('Map segment exceeds exact 64-bit product envelope')
    out=np.arange(first,end,dtype=np.int64)
    i=np.searchsorted(d,out,side='right')-1
    numer=(out-d[i])*ds[i];denom=dd[i]
    quot,rem=np.divmod(numer,denom)
    return s[i]+quot,rem,denom


def iter_varispeed_blocks(audio, plan, *, half_width=48, block_frames=4096):
    """Yield exact-length stereo float32 blocks without temporary PCM files.

    An output sample y maps to the unique fractional input coordinate of the
    declared piecewise map. A symmetric FIR introduces no fixed group delay.
    The real observed shape may still differ due to interpolation, especially
    where the warp changes slope; callers must rerun stock acoustic checks.
    """
    a=np.asarray(audio)
    if a.ndim!=2 or a.shape[1]!=2 or len(a)!=plan.frame_map.source[-1] or a.dtype.kind!='f':
        raise ValueError('Complete native stereo floating PCM must match map length')
    if type(half_width)is not int or not 16<=half_width<=128 or type(block_frames)is not int or not 1<=block_frames<=16384:
        raise ValueError('Bounded sinc kernel and block sizes required')
    if not np.isfinite(a).all():raise ValueError('Invalid nonfinite source PCM')
    if plan.frame_map.source==plan.frame_map.output:
        # Identity is truly sample-identical, including edges; don't needlessly
        # pass an unchanged master deck through any resampler.
        for first in range(0,len(a),block_frames):yield a[first:first+block_frames].astype(np.float32,copy=False)
        return
    shifts=np.arange(-half_width+1,half_width+1,dtype=np.int64)
    beta=9.;normal=np.i0(beta);cutoff=plan.cutoff_nyquist_fraction
    # A small bounded polyphase table avoids computing a sinc and Bessel
    # window for every output frame of a full deck. Interpolate consecutive
    # phases rather than round a desired fractional coordinate to a phase;
    # the inverse map itself is still evaluated exactly from integers.
    phase_count=2048
    phases=np.arange(phase_count+1,dtype=np.float64)/phase_count
    distance=phases[:,None]-shifts[None,:]
    position=distance/half_width
    window=np.i0(beta*np.sqrt(np.maximum(0.,1-position**2)))/normal
    window[abs(position)>=1]=0.
    table=cutoff*np.sinc(cutoff*distance)*window
    table/=np.sum(table,axis=1)[:,None]
    for first in range(0,plan.output_frames,block_frames):
        end=min(plan.output_frames,first+block_frames)
        base,rem,denom=inverse_coordinates(plan,first,end)
        if not rem.any() and base[-1]-base[0]==len(base)-1 and np.all(np.diff(base)==1):
            # Most full-deck maps are identity outside short transition
            # windows. Evaluate their fixed phase FIR without a huge gather.
            if cutoff==1.:
                yield a[base[0]:base[-1]+1].astype(np.float32,copy=False)
            else:
                i=np.clip(np.arange(base[0]+shifts[0],base[-1]+shifts[-1]+1),0,len(a)-1)
                kernel=table[0,::-1]
                result=np.column_stack(tuple(np.convolve(a[i,c],kernel,mode='valid') for c in range(2))).astype(np.float32)
                yield result
            continue
        phase_position=rem.astype(np.float64)/denom*phase_count
        phase_index=np.floor(phase_position).astype(np.int64)
        blend=phase_position-phase_index
        # Neighbouring phases both preserve DC, so interpolation does too.
        right_index=np.minimum(phase_index+1,phase_count)
        weights=table[phase_index]*(1-blend[:,None])+table[right_index]*blend[:,None]
        indices=np.clip(base[:,None]+shifts[None,:],0,len(a)-1)
        result=np.einsum('ij,ijk->ik',weights,a[indices],optimize=False).astype(np.float32)
        if not np.isfinite(result).all():raise ValueError('Invalid interpolated PCM')
        yield result


def render_varispeed(audio, plan, **kw):
    """Complete in-memory render; use the iterator for long streamed decks."""
    result=np.empty((plan.output_frames,2),np.float32);cursor=0
    for block in iter_varispeed_blocks(audio,plan,**kw):
        result[cursor:cursor+len(block)]=block;cursor+=len(block)
    if cursor!=len(result):raise RuntimeError('Incomplete deterministic PCM output')
    return result


def varispeed_from_warp(audio, warp, sample_rate, *, explicit_pitch_change=False,
                        approved_rate_bounds=(.85,1.15), half_width=48, block_frames=4096):
    """Use the existing full-deck warp untouched, including native refinements.

    No local interpolation is silently substituted for a producer. Explicit
    pitch-effect permission is required. Re-run the original rate-safety
    auditor on these same anchors; do not replace its thresholds. The caller
    must next use *the same* plan for aligned voice/drum contributions and
    run all ordinary actual signal gates before accepting anything.
    """
    from copy import deepcopy
    from superdj.timing_safety import audit_warp_rates
    if not warp.get('timing_rate_reference'):
        raise ValueError('The stock immutable intended timing-rate reference is required')
    if warp.get('fine_attack_timing') or warp.get('native_attack_preservation'):
        raise ValueError('Additional post-map signal edits are not part of this recipe')
    rate_check=audit_warp_rates(deepcopy(warp),sample_rate,stage='explicit exact varispeed preflight')
    if not rate_check or not rate_check.get('passed'):
        raise ValueError('Unapproved stock actual timing-rate map')
    plan=make_plan(IntegerFrameMap.from_warp(warp),sample_rate,
                   explicit_pitch_change=explicit_pitch_change,approved_rate_bounds=approved_rate_bounds)
    if warp.get('output_frames')!=plan.output_frames:
        raise ValueError('Map does not cover declared output length')
    output=render_varispeed(audio,plan,half_width=half_width,block_frames=block_frames)
    return output,{**plan.report(),'stock_rate_audit':rate_check}


def native_master_overlap(master_beats, follower_beats, sample_rate, *,
                          explicit_pitch_change=False, approved_rate_bounds=(.85,1.15)):
    """Plan matching *native* metrical positions while leaving one deck exact.

    Input arrays contain matched native beat sample coordinates INCLUDING the
    real window start and endpoint. No inference of a missing attack or a
    rhythmic assignment occurs here. Masters may have nonuniform intervals.
    This returns relative overlap maps, not authority to replace either
    outside deck boundary or a preexisting full-programme shared clock.
    """
    master=tuple(master_beats);follower=tuple(follower_beats)
    if len(master)<2 or len(master)!=len(follower):
        raise ValueError('Master and follower require the same metrical window')
    m0=master[0];f0=follower[0];positions=tuple(x-m0 for x in master)
    follower_pos=tuple(x-f0 for x in follower)
    native_map=IntegerFrameMap(positions,positions)
    slave_map=IntegerFrameMap(follower_pos,positions)
    return native_map,make_plan(slave_map,sample_rate,
                                explicit_pitch_change=explicit_pitch_change,
                                approved_rate_bounds=approved_rate_bounds)
