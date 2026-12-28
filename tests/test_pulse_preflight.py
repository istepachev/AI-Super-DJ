"""Optimistic bounds: a risk alone must never become a musical veto."""
from copy import deepcopy
from math import nan

import pytest

from superdj.pulse_preflight import (
    before_stretch, coverage_floor, local_counts, paired_floor, role_forecast,
)
from superdj.timing_safety import SourceWindowFailure
from superdj.transition_quality import reliability


def warp_for(n, indices, role='head'):
    return {'source_kick_alignment': {role: {'events': [
        {'beat': i, 'offset_seconds': 0.0} for i in indices]}},
        'input_output_beat_mapping': {role: [{'beat': i} for i in range(n+1)]}}


def check(warp, n=64, role='head', preserve=False):
    return before_stretch(warp, {role: n}, allow_native_attack_preservation=preserve)


@pytest.mark.parametrize('first,second,lag,stop', [
    (range(1,9), range(9,17), 0., True),
    (range(1,9), range(8,16), .0015, False),
    (range(1,9), range(8,16), .001501, True),
    (range(1,9), range(1,9), .002999, False),
    (range(1,8), range(5,16), .0002, True),
])
def test_first_timed_deck_vs_optimistic_incoming_bound(first,second,lag,stop):
    from superdj.pulse_preflight import before_incoming
    from superdj.transition_quality import TransitionFailure
    edge = dict(tempo_technique='shared_phase_sync',beats=32,**{'from':'a','to':'b'})
    measured = [dict(role='tail',beat=i,observed_seconds=120+i/2+lag,
                     grid_output_seconds=120+i/2) for i in first]
    measured.extend([dict(role='tail',beat=10,witness_only=True),dict(role='head',beat=11)])
    a = dict(id='a',warp=dict(post_render_transient_audit=dict(final=dict(measured=measured))))
    b = check(warp_for(32,second),32)['head']
    if stop:
        with pytest.raises(TransitionFailure) as err:
            before_incoming(a,edge,b)
        assert err.value.evidence['incoming_stretch_not_started']
        assert err.value.evidence['maximum_possible_common_beats']==sorted(set(first)&set(second))
    else:
        before_incoming(a,edge,b)
    assert before_incoming(a,edge,None) is None
    assert before_incoming({'id':'a'},edge,b) is None


@pytest.mark.parametrize('beats,need', [(4,3), (8,7), (16,8), (32,8), (33,8), (34,9), (64,16), (128,32)])
def test_exact_necessary_minimum(beats, need):
    assert max(paired_floor(beats), coverage_floor(beats-1)) == need
    warp = warp_for(beats, range(1, need+1))
    original = deepcopy(warp)
    assert check(warp, beats)['head']['minimum_possible_to_pass'] == need
    assert warp == original
    warp['source_kick_alignment']['head']['events'].pop()
    with pytest.raises(SourceWindowFailure) as error:
        check(warp, beats)
    assert error.value.role == 'head'
    assert error.value.evidence['source_events'] == need-1


def test_global_minimum_equivalent_for_every_ordinary_length():
    for n in range(1, 257):
        for k in {0, n, max(0, coverage_floor(n)-1), coverage_floor(n)}:
            points = [{'beat': i+1, 'role': 'tail'} for i in range(n)]
            final = dict(measured=points[:k], unverified=points[k:])
            clip = dict(id='a', warp={'post_render_transient_audit': {'final': final}})
            assert reliability([clip], {})['passed'] == (n < 32 or k >= max(8, n*.25))


def test_weak_opening_and_large_phase_change_are_warnings():
    warp = warp_for(64, range(30, 64))
    warp['source_kick_alignment']['head']['events'][2]['offset_seconds'] = .007
    report = check(warp)['head']
    assert report['sections'][0]['observed'] == 0
    assert report['sections'][-1]['end_exclusive'] == 64
    assert report['weak_window_starts_if_audible'][0] == 0
    assert report['longest_gap_if_audible'] == 29
    assert report['adjacent_phase_changes'] == [32, 33]
    assert len(report['warnings']) == 2
    # The late gate can legitimately find an inaudible opening.
    active = set(range(30, 64))
    gap, windows = local_counts(64, active, active)
    assert gap == 0 and all(w['passed'] for w in windows)


def test_missing_mandatory_reference():
    warp = warp_for(64, range(2, 64), 'tail')
    role = warp['source_kick_alignment']['tail']
    role['native_mixture_reference'] = dict(canonical_primary_required_beats=[1,2,3])
    with pytest.raises(SourceWindowFailure) as error:
        check(warp, role='tail')
    assert error.value.role == 'tail'
    assert error.value.evidence['missing_required_source_beats'] == [1]


def test_no_cross_application_to_other_paths():
    assert check(warp_for(64, [])) == {}
    assert check(warp_for(64, [1]), preserve=True) == {}
    assert check(warp_for(64, [1]), n=32) == {}
    assert check(warp_for(64, [1]), role='tail') == {}
    warp = warp_for(64, [])
    warp['source_kick_alignment']['tail'] = {'events':[{'beat': 2}]}
    with pytest.raises(SourceWindowFailure):
        check(warp)


def test_known_impossible_nonmonotone_map_stops_before_stretch():
    warp = warp_for(64, range(1,64))
    warp['source_attack_controls_unapplied'] = True
    with pytest.raises(SourceWindowFailure, match='another compatible window') as error:
        check(warp)
    assert error.value.evidence['affected_roles'] == ['head']
    assert check(warp, preserve=True) == {}


@pytest.mark.parametrize('events', [[dict(beat=1)]*2, [dict(beat=1,offset_seconds=nan)],
                                    [dict(beat=0)], [dict(beat=3.7)], [dict(beat=True)]])
def test_invalid_clock_is_not_a_music_rejection(events):
    with pytest.raises(ValueError) as info:
        role_forecast(dict(events=events), 8)
    assert type(info.value) is ValueError


def test_rank_attached_before_stretch_only_for_complete_source_clocks():
    warp = warp_for(32, range(1,32))
    assert 'inspection_order' not in check(warp, 32)['head']
    for i, point in enumerate(warp['input_output_beat_mapping']['head']):
        point.update(source_seconds=40+i*.486, output_seconds=i*.5)
    warp['source_kick_alignment']['head']['events'][3]['offset_seconds'] = -.023
    original = deepcopy(warp)
    report = check(warp,32)['head']
    rank = report['inspection_order']
    assert rank['source_only'] and rank['advisory_only'] and not rank['output_measured']
    assert len(set(rank['inspect_first'])) == 8
    assert all(1 <= i < 32 for i in rank['inspect_first'])
    assert warp == original


def _frozen(n, indices, *, role='tail', lag=0., source=None):
    fixed = set(indices)
    final = dict(measured=[dict(role=role, beat=i, view='primary',
                               grid_output_seconds=250+i/2, observed_seconds=250+i/2+lag)
                           for i in sorted(fixed)],
                 unverified=[dict(role=role, beat=i) for i in range(1, n) if i not in fixed])
    return dict(id='a' if role == 'tail' else 'b',
                warp=dict(source_kick_alignment={role:source or {}},
                          post_render_transient_audit=dict(final=final)))


def _shared(n):
    return {'from':'a', 'to':'b', 'tempo_technique':'shared_phase_sync', 'beats':n}


@pytest.mark.parametrize('n,count,lag,reason', [
    (8, 7, .003, None), (16,8,-.003,None),
    (16,8,-.003001,'individual rendered'), (32,7,.0001,'acoustic attack'),
    (64,15,0.,'rhythm coverage'), (64,16,.003,None),
    (64,63,.003001,'individual rendered'), (64,0,0.,'acoustic attack'),
])
def test_frozen_deck_has_only_necessary_vetoes(n,count,lag,reason):
    from superdj.pulse_preflight import before_next_track
    from superdj.transition_quality import TransitionFailure, preflight_decks
    from superdj.kick_grid import validate_overlap_attacks
    edge = _shared(n)
    prior = _frozen(n,range(1,count+1),lag=lag)
    complete = _frozen(n,range(1,n),role='head')
    pair = [prior, complete]
    original = deepcopy(pair)
    def final():
        validate_overlap_attacks(pair,[deepcopy(edge)])
        preflight_decks(pair,edge)
    if reason:
        with pytest.raises(TransitionFailure, match=reason) as caught:
            before_next_track(prior, edge)
        evidence = caught.value.evidence
        assert evidence['incoming_preparation_not_started']
        assert evidence['failed_track']=='a' and evidence['failed_roles']==['tail']
        assert not evidence['combined_wave_checked'] and not evidence['timing_gate_relaxed']
        with pytest.raises((TransitionFailure, ValueError), match=reason):
            final()
    else:
        assert before_next_track(prior, edge) is None
        final()
    assert original == pair


@pytest.mark.parametrize('source,reason', [
    (dict(native_mixture_reference={'canonical_primary_required_beats':[9]}),'causal primary'),
    (dict(native_mixture_reference={'initial_front_required_beats':[1]}),'initial fronts'),
    (dict(low_frequency_gap_recovery={'recovered_beats':[1]}),'source bass'),
    (dict(low_frequency_gap_recovery={'recovered_beats':[2]},
          native_mixture_reference={'bass_visible_beats':[2],'mixture_bass_visible_beats':[]}),
     'recovered bass signatures'),
    (dict(native_estimate_witnesses={'required_mixture_beats':[1]}),'body witnesses'),
])
def test_outgoing_native_requirements_survive_early_check(source, reason):
    from superdj.pulse_preflight import before_next_track
    from superdj.transition_quality import TransitionFailure
    from superdj.kick_grid import validate_overlap_attacks
    prior = _frozen(32,range(1,9),source=source)
    with pytest.raises(TransitionFailure,match=reason):
        before_next_track(prior, _shared(32))
    with pytest.raises(ValueError,match=reason):
        validate_overlap_attacks([prior,_frozen(32,range(1,32),role='head')],[_shared(32)])


def test_separate_proof_never_substitutes_for_shared_clock_or_adds_a_beat():
    from superdj.pulse_preflight import before_next_track
    from superdj.transition_quality import TransitionFailure
    source = dict(native_estimate_witnesses={'required_mixture_beats':[11]})
    prior = _frozen(32,range(1,8),source=source)
    rows = prior['warp']['post_render_transient_audit']['final']['measured']
    proof = dict(role='tail', beat=11, view='native_estimate_mixture', witness_only=True,
                 expected_seconds=120., observed_seconds=120., delay_seconds=0.)
    rows.append(proof)
    rows.append(dict(role='head',beat=8,view='primary'))
    with pytest.raises(TransitionFailure,match='acoustic attack'):
        before_next_track(prior, _shared(32))
    rows.append(dict(rows[0],beat=8))
    before_next_track(prior, _shared(32))
    proof.update(observed_seconds=120.003001, delay_seconds=.003001)
    with pytest.raises(TransitionFailure,match='mapped physical reference'):
        before_next_track(prior, _shared(32))
    proof.update(observed_seconds=120., delay_seconds=0.)
    rows.append(dict(rows[0],view='bass_body',observed_seconds=250.503001))
    with pytest.raises(TransitionFailure,match='individual rendered') as error:
        before_next_track(prior, _shared(32))
    assert error.value.evidence['offending_beats'] == [1]


def test_frozen_check_defers_on_missing_evidence_and_unshared_clock():
    from superdj.pulse_preflight import before_next_track
    assert before_next_track({'id':'a'},_shared(32)) is None
    assert before_next_track({}, {}) is None
    with pytest.raises(ValueError,match='Inconsistent outgoing'):
        before_next_track({'id':'z'},_shared(32))


def test_warnings_do_not_assume_recovery_policy_and_never_approve_stretch():
    from superdj.pulse_preflight import source_warnings
    warp = warp_for(32, [1,2])
    report = source_warnings(warp)['head']
    assert report['advisory_only'] and not report['output_measured']
    assert report['insufficient_source_support']
    assert check(warp, n=32, preserve=True) == {}
    assert source_warnings(warp_for(32, [])) == {}
    warp['input_output_beat_mapping']['head'][3]['beat'] = 1
    assert source_warnings(warp) == {}
