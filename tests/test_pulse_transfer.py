"""Timing of two decks relative to one common frame clock."""
from copy import deepcopy

import pytest

from superdj.pulse_transfer import pair_forecast


def side(role, offsets, *, base=0, unsupported=(), rate=48000):
    targets = [base+i*6000 + i%3 for i in range(48)]
    cells, measured = [], []
    for i, target in enumerate(targets):
        if i not in offsets:
            cells.append([target, None, 'missing', False, None])
            continue
        off = offsets[i]
        cells.append([target, target+off, 'observed', i not in unsupported,
                      round(off*1.e6/rate, 3)])
        measured.append([i, target+off, off, 999., i not in unsupported, .999, .25])
    return dict(source_subdivisions=dict(
        rate=rate, divisions=4, roles={role:dict(target_frames=targets, cells=cells)}),
        rendered_subdivisions={role:dict(measured=measured)})


@pytest.mark.parametrize('project', [False, True])
def test_opposing_offsets_hidden_by_individual_limits(project):
    a = side('tail',{0:0, 1:-85, 6:-72, 7:-72, 25:-4, 40:3, 47:-100},base=560000)
    b = side('head',{1:125, 6:72, 7:73, 25:-4, 40:4, 45:117, 47:100})
    if project:
        b.pop('rendered_subdivisions')
    original = deepcopy([a,b])
    q = pair_forecast(a,b,48000,project_incoming=project)
    assert q['advisory_only'] and not q['combined_wave_checked']
    assert q['slots']==48 and q['paired']==6
    assert q['check_slots']==[1,7,47]
    assert q['max_gap_us']==4375.
    assert q['offsets_us'][0]==[1,-1770.833,2604.167,4375.]
    assert [w['paired'] for w in q['by_division']]==[1,2,1,2]
    assert [w['check_slots'] for w in q['by_third']]==[[1,7],[],[47]]
    assert 0 in q['unknown_b'] and 45 in q['unknown_a']
    assert [a,b]==original


def test_unsupported_silence_is_unknown_even_when_both_grids_match():
    a = side('tail',{1:0, 2:0},unsupported={1})
    b = side('head',{1:0, 2:0},unsupported={2})
    result = pair_forecast(a,b,48000)
    assert result['paired']==0 and result['max_gap_us'] is None
    assert all(w['max_gap_us'] is None for w in result['by_third'])
    assert not pair_forecast(None,b,48000)
    b['source_subdivisions']['roles']['head']['target_frames'][3]+=1
    assert 'unavailable' in pair_forecast(a,b,48000)


def test_mixed_evidence_does_not_fall_back_to_a_plan():
    a = side('tail',{1:-100})
    b = side('head',{1:100})
    b['rendered_subdivisions']['head']['measured'][0][2]+=1
    with pytest.raises(ValueError,match="Inconsistent observed"):
        pair_forecast(a,b,48000)
    b.pop('rendered_subdivisions')
    assert not pair_forecast(a,b,48000)
    assert pair_forecast(a,b,48000,project_incoming=True)['check_slots']==[1]
    with pytest.raises(ValueError,match="rate"):
        pair_forecast(a,b,44100,project_incoming=True)


def test_two_sources_have_explicit_advisory_scope_and_absolute_errors():
    a = side('tail', {1:-85, 2:10, 3:12, 4:48, 5:112, 6:0}, base=560000)
    b = side('head', {1:125, 2:-2, 3:-1, 4:48, 5:112, 7:0})
    for w in (a,b):
        del w['rendered_subdivisions']
    with pytest.raises(ValueError,match='source-only'):
        pair_forecast(a,b,48000,project_outgoing=True)
    assert not pair_forecast(a,b,48000,project_incoming=True)
    q = pair_forecast(a,b,48000,project_outgoing=True,project_incoming=True)
    assert q['stage']=='both sources before stretch'
    assert q['advisory_only'] and q['outgoing_projected'] and q['incoming_projected']
    assert q['off_clock_250us_a']==q['off_clock_250us_b']==[1,4,5]
    assert q['above_250us']==[1,3] and q['check_slots']==[1]
    assert [w['above_250us'] for w in q['by_division']]==[[],[1],[],[3]]
    assert 6 in q['unknown_b'] and 7 in q['unknown_a']
    assert not q['combined_wave_checked']
