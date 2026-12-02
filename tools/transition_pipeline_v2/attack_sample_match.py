"""Independent native-rate physical attack-family index.

No invented beat from an expected grid is labelled an observed event. No
8 kHz sample rounding is used. Matching operates on short, padded physical
stereo PCM slices and reports UNKNOWN when the family is not recognizable.
This is additional evidence; the frozen stock audio gates remain necessary.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Mapping

import numpy as np
from scipy.signal import butter, sosfiltfilt, correlate


INDEX_VERSION='native-stereo-sample-family-v1'


@dataclass(frozen=True)
class PhysicalFamilyIndex:
    family: str
    sample_rate: int
    band_hz: tuple[float,float]
    pre_frames: int
    post_frames: int
    search_frames: int
    reference_source_frame: int
    source_digest: str
    candidate_frames: tuple[tuple[object,int],...]
    source_context_bounds: tuple[int,int]
    template: np.ndarray
    observed: tuple[tuple[object,int],...]
    audit: tuple[dict,...]

    def project(self, sample_map, *, map_source_origin_frame=0, output_origin_frame=0):
        """One inexpensive planning query, even after changing mix effects."""
        if type(map_source_origin_frame)is not int or type(output_origin_frame)is not int:
            raise TypeError('Source/output clock origins require integer samples')
        return {beat:sample_map.project(frame-map_source_origin_frame)+output_origin_frame
                for beat,frame in self.observed}

    @property
    def cache_key(self):
        return (INDEX_VERSION,self.source_digest,self.sample_rate,self.band_hz,
                self.pre_frames,self.post_frames,self.search_frames,self.family,
                self.reference_source_frame,self.candidate_frames,self.source_context_bounds)


def _validate(audio,sr,band):
    a=np.asarray(audio)
    if a.ndim!=2 or a.shape[1]!=2 or a.dtype.kind!='f':
        raise ValueError('Native stereo floating PCM required')
    if type(sr)is not int or sr<8000 or not 0<band[0]<band[1]<sr/2:
        raise ValueError('Invalid native rate/band')
    return a,butter(3,band,'bandpass',fs=sr,output='sos')


def _filtered_window(a,lo,hi,sos,pad):
    # Require real pre/post context. Reflecting a cropped source at the edge
    # would manufacture a different transient and a false certainty.
    if not 0<=lo-pad<=lo<hi<=hi+pad<=len(a):return None
    raw=a[lo-pad:hi+pad]
    if not np.isfinite(raw).all():raise ValueError('Nonfinite physical PCM window')
    return sosfiltfilt(sos,raw.astype(np.float64),axis=0)[pad:pad+(hi-lo)]


def _match(a,target,template,*,pre,sos,pad,search,separation,min_correlation):
    context=_filtered_window(a,target-pre-search,target-pre+len(template)+search,sos,pad)
    if context is None:return dict(status='UNKNOWN',reason='real filter context missing')
    # Sum coherent channel correlation terms, not channels. This also
    # preserves evidence of an intentionally antiphase stereo transient.
    template=np.asarray(template,dtype=np.float64)
    energy=np.sum(context*context,axis=1)
    power=np.r_[0.,np.cumsum(energy,dtype=np.float64)]
    power=power[len(template):]-power[:-len(template)]
    t_power=float(np.sum(template*template))
    cross=sum(correlate(context[:,c],template[:,c],mode='valid',method='fft') for c in range(2))
    # Cumulative differences can cancel to numerical zero in a quiet tail,
    # while FFT correlation still contains floating roundoff. Such a tail is
    # not a physical match: exclude only the numerical-noise floor before
    # evaluating NCC. This does not introduce a musical quality threshold.
    scores=np.zeros_like(cross)
    valid=power>max(float(np.max(power))*1e-12,1e-24)
    scores[valid]=np.clip(cross[valid]/np.sqrt(power[valid]*max(t_power,1e-30)),-1.,1.)
    peak=int(np.argmax(scores));outside=abs(np.arange(len(scores))-peak)>separation
    margin=float(scores[peak]-max(scores[outside],default=-1.))
    confidence=float(scores[peak]);frame=int(target+peak-search)
    if confidence<min_correlation or margin<.02 or not 2<peak<len(scores)-3 or t_power<=1e-24:
        return dict(status='UNKNOWN',reason='ambiguous or unsupported physical family',
                    candidate_frame=frame,template_correlation=confidence,alternative_peak_margin=margin)
    return dict(status='OBSERVED',frame=frame,offset_frames=frame-target,
                template_correlation=confidence,alternative_peak_margin=margin,
                coordinate_resolution_frames=1,
                interpretation='matched waveform feature relative to verified native family reference; not an inferred quarter-note')


def index_native_family(audio, sample_rate, *, native_candidates: Mapping,
                        reference_source_frame: int, source_digest: str, family: str,
                        attack_band_hz=(1800,3200), source_origin_frame=0,
                        pre_seconds=.012, post_seconds=.045, search_seconds=.035):
    """Refine one already recognized native event family at actual sample rate.

    The reference frame is a physical seed selected by a prior source detector,
    NOT an arbitrary beat-grid point. Its chosen waveform feature defines this
    family's relative sample origin. Only independently matchable candidates
    enter the compact geometric index; unresolved candidates remain explicit.
    `source_digest` must identify the caller's immutable actual PCM source.
    Different detector bands/types get different cache keys. No audio written.
    """
    a,sos=_validate(audio,sample_rate,attack_band_hz)
    if not isinstance(family,str) or not family or not isinstance(source_digest,str) or not source_digest:
        raise ValueError('Source identity and independently recognized family required')
    if type(reference_source_frame)is not int or type(source_origin_frame)is not int:
        raise TypeError('Source coordinate must be integer native sample')
    if not .006<=pre_seconds<=.050 or not .012<=post_seconds<=.085 or not .008<=search_seconds<=.1:
        raise ValueError('Bounded physical analysis windows required')
    pre=round(pre_seconds*sample_rate);post=round(post_seconds*sample_rate)
    search=round(search_seconds*sample_rate);separation=round(.003*sample_rate)
    pad=max(round(.12*sample_rate),round(8*sample_rate/attack_band_hz[0]))
    seed=reference_source_frame-source_origin_frame
    template=_filtered_window(a,seed-pre,seed+post,sos,pad)
    if template is None:raise ValueError('Native reference lacks real PCM context')
    check=_match(a,seed,template,pre=pre,sos=sos,pad=pad,search=search,
                 separation=separation,min_correlation=.90)
    if check.get('status')!='OBSERVED' or abs(check['frame']-seed)>1:
        raise ValueError('Native reference waveform not uniquely identifiable')
    rows=[];observed=[]
    for beat,frame in native_candidates.items():
        if type(frame)is not int:raise TypeError('Native detector coordinates require integer samples')
        row=_match(a,frame-source_origin_frame,template,pre=pre,sos=sos,pad=pad,
                   search=search,separation=separation,min_correlation=.85)
        row={**row,'event':beat,'index_candidate_frame':frame,'family':family}
        if 'frame'in row:
            row['frame']+=source_origin_frame
            observed.append((beat,row['frame']))
        if 'candidate_frame'in row:row['candidate_frame']+=source_origin_frame
        rows.append(row)
    template=template.astype(np.float32);template.setflags(write=False)
    return PhysicalFamilyIndex(family,sample_rate,tuple(attack_band_hz),pre,post,search,
            reference_source_frame,source_digest,tuple(native_candidates.items()),
            (source_origin_frame,source_origin_frame+len(a)),
            template,tuple(observed),tuple(rows))


def compare_rendered_family(index: PhysicalFamilyIndex, pcm, expected, *, output_origin_frame=0,
                            search_seconds=.035, native_source_pcm=None,
                            native_source_origin_frame=0, native_source_digest=None):
    """Independent actual output witness, preserving one-frame resolution.

    `expected` maps source-observed labels to exact projected frame Fractions
    or ints on the output clock. Unrecognized source events are not promoted
    merely because a different output family happens to land on the grid.
    The original calibrated gates, not this diagnostic, accept the transition.
    Optionally extract the exact corresponding individual event waveform from
    the immutable native PCM, instead of comparing every output event with
    a single family seed. This avoids falsely blaming a naturally different
    member of a native family on the stretcher.
    """
    a,sos=_validate(pcm,index.sample_rate,index.band_hz)
    if type(output_origin_frame)is not int or not .008<=search_seconds<=.1:
        raise ValueError('Valid integer output clock and bounded search required')
    sr=index.sample_rate;search=round(search_seconds*sr)
    pad=max(round(.12*sr),round(8*sr/index.band_hz[0]));separation=round(.003*sr)
    if native_source_pcm is not None:
        if native_source_digest!=index.source_digest or type(native_source_origin_frame)is not int:
            raise ValueError('Exact corresponding native PCM identity and integer origin required')
        native,_=_validate(native_source_pcm,sr,index.band_hz)
    else:native=None
    rows=[];observed=dict(index.observed)
    for event,target in expected.items():
        if not isinstance(target,(Fraction,int)):raise TypeError('Projected coordinate must be exact')
        if event not in observed:
            rows.append(dict(status='UNKNOWN',event=event,reason='native family unavailable'));continue
        nearest=round(target);local=nearest-output_origin_frame
        template=index.template
        if native is not None:
            source=observed[event]-native_source_origin_frame
            template=_filtered_window(native,source-index.pre_frames,source+index.post_frames,sos,pad)
            if template is None:
                rows.append(dict(status='UNKNOWN',event=event,reason='corresponding native PCM context unavailable'));continue
        row=_match(a,local,template,pre=index.pre_frames,sos=sos,pad=pad,
                   search=search,separation=separation,min_correlation=.90)
        row={**row,'event':event,'nominal_target_frame':str(target),'source_frame':observed[event],
             'template_scope':'matching individual native event' if native is not None else 'repeated family reference'}
        if 'frame'in row:
            row['frame']+=output_origin_frame
            error=Fraction(row['frame'])-target
            row['offset_frames']=float(error);row['error_seconds']=float(error/sr)
        if 'candidate_frame'in row:row['candidate_frame']+=output_origin_frame
        rows.append(row)
    measured=[abs(r['error_seconds']) for r in rows if r['status']=='OBSERVED']
    return dict(index_version=INDEX_VERSION,source_digest=index.source_digest,rows=rows,
                observed=len(measured),expected=len(rows),all_expected_observed=len(measured)==len(rows) and bool(rows),
                maximum_observed_error_seconds=max(measured,default=None),
                hard_veto_supported=False,requires_stock_audio_checks=True)
