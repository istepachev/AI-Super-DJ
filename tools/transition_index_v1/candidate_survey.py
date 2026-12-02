"""Exact per-source geometry survey across a caller's finite CUE pool.

One survey is reusable for all frequency/gain recipes with the identical
effective input timeline. No claim about an unenumerated CUE or new source edit.
"""
from collections import Counter
from copy import deepcopy
import hashlib,math,pickle
from local_index import source_view,source_sha

class SourceSurvey:
    def __init__(self,render,sync,memo,warp_memo):
        self.render=render;self.sync=sync;self.memo=memo;self.warp=warp_memo;self.stats=Counter()

    def run(self,record,*,next_bpm,trim_start,head,incoming_frames,cues,bars,maximum_play_seconds,
            sample_rate=48000,max_tempo_change=.4,max_local_warp_change=.15,minimum_grid_confidence=.75,
            tempo_ramp_seconds=15.,normal_chapter_required=True):
        if type(bars)is not int or bars<=0 or incoming_frames<0 or not cues or any(not isinstance(c,(float,int))or not math.isfinite(c)for c in cues):
            raise ValueError('Invalid exact CUE survey inputs')
        # Integral counts, original float CUE precision, exact fixed opposite
        # clock, and source grid all bind. No path, other track or method label.
        source=source_view(record);cues=tuple(dict.fromkeys(cues))
        factors=(self.memo.version,'source_survey_v1',source_sha(record),source,next_bpm,trim_start,head,incoming_frames,cues,bars,maximum_play_seconds,
                 sample_rate,max_tempo_change,max_local_warp_change,minimum_grid_confidence,tempo_ramp_seconds,normal_chapter_required)
        key=hashlib.sha256(pickle.dumps(factors,protocol=5)).hexdigest();hit=self.memo.get(key)
        if hit is not None:self.stats['survey_hits']+=1;return hit
        self.stats['survey_misses']+=1
        render=self.render;grid=render._grid(record,minimum_grid_confidence)
        if not grid[0]and not render._local_validation_possible(record,grid):
            return dict(state='UNKNOWN',scope='supplied_CUE_pool',reason=grid[1],points=[],all_supplied_cues_refused=False)
        clock=self.sync.shared_clock(record['bpm'],next_bpm,bars*4,sample_rate);points=[]
        for cue in cues:
            self.stats['cue_probes']+=1;result={'cue':cue,'state':'UNKNOWN'}
            if not trim_start<cue<=record['duration']:
                result.update(state='REJECT',reason='CUE outside exact source span');points.append(result);continue
            try:
                tail=render._select_window(record,grid,region='tail',count=bars,beat_count=None if bars==1 else bars*4,
                    locked_cue_seconds=cue,target_bpm=record['bpm'],sample_rate=sample_rate,max_trim_seconds=record['duration'],
                    max_local_warp_change=max_local_warp_change,minimum_grid_confidence=minimum_grid_confidence)
                tail.clock=clock;tail.frames=clock['frames']
                a=dict(trim_start=trim_start,trim_end=cue,source_frames=round((cue-trim_start)*sample_rate),sample_rate=sample_rate,head=deepcopy(head),tail=tail,
                       max_tempo_change=max_tempo_change,max_local_warp_change=max_local_warp_change,tempo_ramp_seconds=tempo_ramp_seconds)
                frames=self.warp.frames(render._warp_anchors,'unused_programme_context',record,**a)
            except render.RenderError as err:
                text=str(err)
                # Known geometry-only failures; other failures propagate as
                # unknown (or unexpected exceptions as service failures).
                recognized=text in {'Head and tail overlaps intersect; shorter transitions are required','Locked cue does not leave a complete transition window',
                    'Native beat-count exception exceeds timing correction limits','Native beat-count boundary exceeds permitted trim limits',
                    'Locked cue is not on the supplied beat grid; review it instead of moving it','Locked cue is not on the supplied downbeat grid; review it instead of moving it',
                    'Locked cue does not leave a complete transition window','A locked cue does not leave a complete transition window','Locked cue lacks a full bar window',
                    'Planned musical tempo change exceeds the per-deck limit','No body remains for a continuous tempo ramp outside the overlaps'}
                recognized=recognized or (text.startswith('No stable ')and 'window within the permitted trim/correction limits' in text)or(text.startswith('Local timing correction ')and ' exceeds 'in text)
                result.update(state='REJECT'if recognized else'UNKNOWN',reason=text);points.append(result);continue
            played=frames/sample_rate;chapter=played-clock['frames']/sample_rate;solo=played-(clock['frames']+incoming_frames)/sample_rate
            fit=solo>=8 and 60<=played<=maximum_play_seconds+.05 and (not normal_chapter_required or 179.95<=chapter<=240.05)
            result.update(state='PASS'if fit else'REJECT',reason='Original nominal body/full-play/chapter prerequisites'if not fit else'Original nominal geometry only',
                output_frames=frames,overlap_frames=clock['frames'],chapter_seconds=chapter,solo_seconds=solo,played_seconds=played);points.append(result)
        all_refused=bool(points)and all(x['state']=='REJECT'for x in points)
        result=dict(state='REJECT'if all_refused else'UNKNOWN',scope='supplied_CUE_pool',binding=key,points=points,
            all_supplied_cues_refused=all_refused,counts=dict(Counter(p['state']for p in points)),actual_audio_approved=False)
        if not any(p['state']=='UNKNOWN'for p in points):self.memo.put(key,result)
        return result

def first_compatible_cues(outgoing,incoming,*,bad,check_outgoing,check_incoming):
    """Exact old traversal with lazy independent source-window evaluation.

    Preserve preference/refusal ordering. Only factor the same immutable
    per-side window checks out of the Cartesian combinations. The caller must
    supply pure source-window functions for this specific immutable context.
    """
    a_cache={};b_cache={};probes=0
    for a in outgoing:
        for b in incoming:
            if bad(a,b):continue
            probes+=1
            if a not in a_cache:a_cache[a]=check_outgoing(a)
            if a_cache[a]!='fits':continue
            if b not in b_cache:b_cache[b]=check_incoming(b)
            if b_cache[b]=='fits':return (a,b),dict(combinations=probes,outgoing_checks=len(a_cache),incoming_checks=len(b_cache))
    return None,dict(combinations=probes,outgoing_checks=len(a_cache),incoming_checks=len(b_cache))
