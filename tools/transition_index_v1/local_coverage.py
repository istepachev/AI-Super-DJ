"""Necessary local coverage bounds before expensive blend work.

The original gate checks audible actual routed decks in 16-beat windows and
an eight-beat maximum unrecognized run. Unknown source/detector/gain evidence
cannot be turned into silence or a guaranteed failure.
"""
from math import ceil

def mask(beats,count):
    result=0
    for beat in beats:
        if type(beat)is not int or not 0<beat<count:raise ValueError('Invalid interior beat index')
        result|=1<<beat
    return result

def longest_run(value):
    length=0
    while value:value&=value>>1;length+=1
    return length

def optimistic_bound(count,*,guaranteed_audible,possible_audible,possible_recognized,exact_binding_verified):
    """Hard rejection requires *independently proved* bounds for this route.

    guaranteed_audible ⊆ actual audible ⊆ possible_audible;
    actual recognized ⊆ possible_recognized. These are obligations of the
    caller, not inferred from a source RMS proxy or predicted attack time.
    """
    if exact_binding_verified is not True:return dict(state='UNKNOWN',hard_reject=False,reason='Audibility/recognition bounds not independently established')
    if type(count)is not int or not 4<=count<=256:raise ValueError('Original coverage beat count required')
    definite=mask(guaranteed_audible,count);potential=mask(possible_audible,count);recognition=mask(possible_recognized,count)
    if definite&~potential:raise ValueError('Impossible audibility bound')
    width=min(16,count);starts=sorted(set([*range(0,count-width+1,4),count-width]));failures=[]
    for first in starts:
        window=((1<<width)-1)<<first;minimum=(definite&window).bit_count()
        if minimum<4:continue
        required=max(2,ceil(.25*minimum));max_known=(potential&recognition&window).bit_count()
        if max_known<required:failures.append(dict(kind='local_coverage',first=first,last=first+width,guaranteed_audible=minimum,maximum_possible_recognized=max_known,required=required))
    run=longest_run(definite&~recognition)
    if run>8:failures.append(dict(kind='guaranteed_unrecognized_run',beats=run,maximum=8))
    if definite and not potential&recognition:failures.append(dict(kind='no_possible_recognized_audible_beat'))
    return dict(state='REJECT'if failures else'UNKNOWN',hard_reject=bool(failures),failures=failures,scope='original local recognition necessary conditions; no actual blend approved')

def replay_original_report(report,count):
    """Validate the saved original post-routing decision from its own counts."""
    if report.get('applicable')is not True:return None
    if report.get('window_beats')!=min(16,count)or report.get('stride_beats')!=4 or report.get('minimum_local_fraction')!=.25:raise ValueError('Original local gate contract changed')
    sides=[]
    for deck in report['decks']:
        unknown=mask(deck['unverified_audible_beat_indices'],count);windows=[]
        for w in deck['windows']:
            required=max(2,ceil(.25*w['audible_beats']));assert w['audible_beats']>=4 and w['required_recognized_beats']==required
            passed=w['recognized_beats']>=required;assert passed==w['passed'];windows.append(passed)
        run=longest_run(unknown);assert run==deck['longest_unverified_audible_beats']and unknown.bit_count()==deck['audible_beats']-deck['recognized_audible_beats']
        passed=all(windows)and run<=8 and(not deck['audible_beats']or bool(deck['recognized_audible_beats']))
        assert passed==deck['sufficient_for_automatic_window'];sides.append(passed)
    assert all(sides)==report['passed'];return all(sides)
