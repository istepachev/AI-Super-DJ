"""Conservative retry and early admission checks from multi-folder sets."""
from copy import deepcopy

import pytest

from superdj import programme as pg
from superdj.rolling_prefix import dependency, signal_edges


def test_only_reporting_fields_are_ignored_by_pcm_lookup():
    source = {'path': 'one.flac', 'provenance': {'source_sha256': 'a'*64}}
    edge = {'from': 'a', 'to': 'b', 'overlap_beats': 32,
            'top7_candidates': [{'id': 'b', 'score': .9}], 'selected_immediate_rank': 1}
    controls = [dict(rate=48000), {'start': .1}, [{'start': 12}]]
    original = deepcopy(edge)

    def lookup(e, inputs=controls):
        return dependency(source, *inputs, signal_edges([e]))

    key = lookup(edge)
    assert key and edge == original
    for field in ('top3_candidates', 'top7_candidates', 'selected_immediate_rank'):
        assert lookup(dict(edge, **{field: 'different'})) == key
    for field in ('from', 'to', 'overlap_beats', 'overlap_bars', 'cue_locks', 'handoff_windows',
                  'mid_energy_mode', 'automatic_overlap_width', 'transition_policy', 'new_control'):
        assert lookup(dict(edge, **{field: 'different'})) != key
    assert lookup(edge, [controls[0], {'start': .1+1/48000}, controls[2]]) != key
    assert lookup(edge, [controls[0], controls[1], [{'start': 13}]]) != key
    assert dependency(dict(source, timeline_edit=True), signal_edges([edge])) is None


def local_search():
    plan = dict(order=list('abcdefgh'))
    pair = ('e', 'f')
    journal = dict(status='failed', attempts=[
        {'attempt': 1, 'from': 'a', 'to': 'b', 'selection': {'changed_track': 'b', 'boundary': 'end'}},
        {'attempt': 2, 'from': 'e', 'to': 'f', 'evidence': {'failed_track': 'e'},
         'selection': {'changed_track': 'e', 'boundary': 'start,end'}},
        {'attempt': 3, 'from': 'e', 'to': 'f', 'evidence': {'failed_track': 'f'}},
    ])
    return plan, journal, pair


def test_remember_only_terminal_searches_with_unchanged_neighbours():
    plan, journal, pair = local_search()
    assert pg._exhausted_local_pair(plan, journal, pair)
    assert not pg._exhausted_local_pair(plan, journal, pair[::-1])
    assert not pg._exhausted_local_pair(plan, dict(journal, status='searching'), pair)
    assert not pg._exhausted_local_pair(plan, dict(journal, attempts=[]), pair)
    for position, replacement in [
        (0, {'from': 'c', 'to': 'd', 'selection': {'changed_track': 'd', 'boundary': 'start'}}),
        (0, {'selection': None}),
        (1, {'attempt': 4}),
        (1, {'evidence': {}}),
        (1, {'selection': {'changed_track': 'e', 'boundary': 'start',
                           'timing_or_pitch_threshold_changed': True}}),
        (1, {'selection': {'changed_track': 'e', 'boundary': 'unknown'}}),
        (2, {'selection': {'changed_track': 'e', 'boundary': 'start'}}),
        (2, {'evidence': {'failed_track': 'c'}}),
    ]:
        other = deepcopy(journal)
        other['attempts'][position].update(replacement)
        assert not pg._exhausted_local_pair(plan, other, pair)


def test_late_pair_rejection_is_specific_to_its_matching_context():
    plan, _, pair = local_search()
    plan['sections'] = {k: {'start': 20., 'end': 190.} for k in plan['order']}
    plan['edges'] = [{'from': a, 'to': b, 'overlap_bars': 8}
                     for a, b in zip(plan['order'], plan['order'][1:])]
    records = [dict(id=k, path=k, source_sha256=k*64, bpm=119.) for k in plan['order']]

    def fingerprint(p, rows=records):
        return pg._trial_identity(p, rows, 48000, pair)

    key = fingerprint(plan)
    remote = deepcopy(plan)
    remote['sections']['b']['start'] += 2
    assert fingerprint(remote) == key
    for owner in 'defg':
        local = deepcopy(plan)
        local['sections'][owner]['start'] += 1 / 48000
        assert fingerprint(local) != key
        altered = [dict(r, bpm=119.01) if r['id'] == owner else r for r in records]
        assert fingerprint(plan, altered) != key
    assert fingerprint(dict(plan, mixing_preferences={'style': 'other'})) != key
    assert pg._trial_identity(plan, records, 44100, pair) != key
    for field in ('tempo', 'tempo_reset', 'harmonic_relation', 'bass_handoff_beats',
                  'mid_handoff_bars', 'whole_spectrum_handoff', 'difficult_transition',
                  'reviewed_layers', 'section_overlap_bars', 'new_control'):
        altered = deepcopy(plan)
        altered['edges'][4][field] = {'seconds': 1/48000}
        assert fingerprint(altered) != key
    altered = deepcopy(plan)
    altered['edges'][4]['top7_candidates'] = ['optional']
    assert fingerprint(altered) == key
    timed = deepcopy(plan)
    timed['edges'][4]['tempo'] = {'target_bpm': 119., 'beatmatch_possible': True}
    assert pg._physical(plan, records, 48000, pair) == pg._physical(timed, records, 48000, pair)
    assert fingerprint(timed) != key
    assert fingerprint(dict(plan, allow_supported_native_clock_recovery=True)) != key
    changed = deepcopy(records)
    changed[5]['cue_candidates'] = [{'start': 42.}]
    assert fingerprint(plan, changed) != key


def test_reserves_ranked_without_hiding_alternatives_or_breaking_locks():
    plan, _, pair = local_search()
    order = tuple(plan['order'])
    plan['sections'] = {k: {'predicted_chapter_seconds': 225.} for k in order}
    folders = {k: 'main' if k != 'x' else 'other' for k in 'abcdefghxyz'}
    by_id = {k: {'duration': 300, 'bpm': 128 if k == 'y' else 120} for k in folders}
    options = []
    for k in 'xyz':
        ids = tuple(k if i == 'f' else i for i in order)
        options.append(pg._Proposal(ids, order=ids))
    request = dict(automatic_selection=True, fixed_order=None, explicit_count=None,
                   minimum_seconds=1500., maximum_seconds=1900.)

    def ranked(*, required=(), locks=(), past=None, **changes):
        return pg._prioritize_local(options, plan, by_id, set(required), locks,
                                    dict(request, **changes), folders, past or {}, 'f', pair)

    assert ranked() == [options[2], options[1], options[0]]
    assert ranked(past={'z': 1})[:2] == [options[1], options[2]]
    assert ranked(locks=[pair]) == options
    assert ranked(required='f') == options
    assert ranked(fixed_order=list(order)) == options
    assert ranked(automatic_selection=False) == options
    assert ranked(past={'f': 2})[0].order == tuple('abcdegh')
    assert len(ranked(past={'f': 2}, explicit_count=8)) == len(options)
    assert len(ranked(past={'f': 2}, minimum_seconds=1620.)) == len(options)
    assert len(ranked(past={'f': 2}, primary_source_share={'main_ids': list('abcdef'), 'percent': 80})) == len(options)


def test_automatic_seed_rejects_replaced_sources_and_wrong_geometry():
    from types import SimpleNamespace
    args = SimpleNamespace(mode='auto')
    records = [dict(id=k, source_sha256=k*64) for k in 'abcd']
    seed = {'source_sha256': {'a': 'a'*64, 'b': 'b'*64},
            'anchor': {'order': ['a', 'b'], 'edges': [{'from': 'a', 'to': 'b'}]}}
    manifest = {'programme': {'automatic_selection': True, 'recovery_seed': seed}}
    assert pg._initial_proposal(args, tuple('abcd'), records, manifest).prefix == ('a', 'b')
    seed['source_sha256']['a'] = 'z'*64
    with pytest.raises(ValueError, match='changed'):
        pg._initial_proposal(args, tuple('abcd'), records, manifest)
    seed['source_sha256']['a'] = 'a'*64
    seed['anchor']['edges'] = []
    with pytest.raises(ValueError, match='adjacent'):
        pg._initial_proposal(args, tuple('abcd'), records, manifest)


def test_anonymized_training_searches_retain_only_complete_local_refusals():
    # Ten terminal recovery journals. Track numbers are positions within each
    # specific order. No music, private path, song identifier or label as input.
    # (proposal, length, failed pair, (from, to, failed deck, change, boundary))
    samples = [
        (1, 34, (0, 1), [
            (0, 1, 0, 0, 'backend_profile'),
            (0, 1, 0, None, None),
        ]),
        (2, 34, (0, 1), [
            (0, 1, 0, 0, 'backend_profile'),
            (0, 1, 0, None, None),
        ]),
        (5, 34, (11, 12), [
            (0, 1, 0, 0, 'backend_profile'),
            (0, 1, 1, 1, 'backend_profile'),
            (0, 1, 1, 1, 'start,end'),
            (0, 1, 1, 1, 'start'),
            (3, 4, 3, 3, 'backend_profile'),
            (3, 4, 3, 3, 'end'),
            (5, 6, 5, 5, 'end'),
            (4, 5, 5, 5, 'backend_profile'),
            (7, 8, 7, 7, 'end'),
            (10, 11, 11, 11, 'start'),
            (11, 12, 12, 12, 'backend_profile'),
            (11, 12, 12, 12, 'start,end'),
            (11, 12, 12, None, None),
        ]),
        (7, 34, (11, 12), [
            (0, 1, 0, 0, 'backend_profile'),
            (5, 6, 5, 5, 'end'),
            (11, 12, 12, 12, 'backend_profile'),
            (11, 12, 11, 11, 'end'),
            (11, 12, 11, 11, 'end'),
            (11, 12, 11, None, None),
        ]),
        (8, 34, (13, 14), [
            (11, 12, 11, 11, 'backend_profile'),
            (13, 14, 14, 14, 'backend_profile'),
            (13, 14, 14, 14, 'start,end'),
            (13, 14, 14, None, None),
        ]),
        (9, 34, (13, 14), [
            (13, 14, 14, 14, 'start'),
            (13, 14, 14, 14, 'start'),
            (13, 14, 14, None, None),
        ]),
        (10, 34, (12, 13), [
            (12, 13, 13, 13, 'start'),
            (12, 13, 13, 13, 'start'),
            (12, 13, 13, None, None),
        ]),
        (11, 34, (13, 14), [
            (13, 14, 14, 14, 'backend_profile'),
            (13, 14, 14, 14, 'start,end'),
            (13, 14, 14, None, None),
        ]),
        (13, 34, (14, 15), [
            (14, 15, 15, 15, 'backend_profile'),
            (14, 15, 15, 15, 'start,end'),
            (14, 15, 15, 15, 'start,end'),
            (15, 16, 15, 15, 'end'),
            (14, 15, 15, None, None),
        ]),
        (14, 34, (14, 15), [
            (14, 15, 15, 15, 'backend_profile'),
            (14, 15, 15, 15, 'start,end'),
            (14, 15, 15, 15, 'start,end'),
            (14, 15, 15, None, None),
        ]),
    ]
    accepted = []
    for no, size, pair, steps in samples:
        order = [str(i) for i in range(size)]
        attempts = []
        for i, (a, b, owner, changed, boundary) in enumerate(steps, 1):
            step = {'attempt': i, 'from': str(a), 'to': str(b),
                    'evidence': {'failed_track': str(owner)}}
            if changed is not None:
                step['selection'] = {'changed_track': str(changed), 'boundary': boundary}
            attempts.append(step)
        journal = {'status': 'failed', 'attempts': attempts}
        if pg._exhausted_local_pair({'order': order}, journal, tuple(map(str, pair))):
            accepted.append(no)
    # 5 changed the outgoing deck in the preceding pair. 13 left the
    # failed pair, edited its neighbour and returned. Both need recomputation.
    assert accepted == [1, 2, 7, 8, 9, 10, 11, 14]
