"""Portable regressions for the retained V3 computations and persistence.

These are synthetic contracts; no saved private programme, model or audio is
needed and no claim about the musical suitability of a real pair is made.
"""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import json
import sqlite3

import numpy as np
import pytest

from superdj import render, sync
from tools.transition_pipeline_v2 import cue_matrix as up, pair_geometry_v3 as geometry
from tools.transition_pipeline_v2 import effect_reuse_v3 as effects, verdict_journal_v3 as journal
from tools.transition_pipeline_v2 import strict_ladder
from tools.transition_pipeline_v2 import learning_summary_v3 as learning
from tools.transition_pipeline_v2 import catalogue
from tools.transition_pipeline_v2 import source_preflight_v3


def test_geometry_codec_preserves_original_window_and_exact_array():
    codec = geometry.MetadataCodec(up, render)
    window = render._Window(np.array([1., 2., 3.], dtype=np.float64), 2., 4, 120., 4000,
                            {'first': 3., 'second': np.int64(8)}, sync.shared_clock(120., 120., 4, 8000))
    restored = codec.decode(codec.encode(window))
    assert type(restored) is render._Window
    assert up._window_key(restored) == up._window_key(window)
    np.testing.assert_array_equal(restored.times, window.times)


def test_original_stock_and_source_pins_are_retained_without_relaxation():
    # These are the exact reviewed source representations in .gitattributes.
    source_preflight_v3.verify_engine(Path(up.__file__).parent, source_preflight_v3.ENGINE_PINS)
    assert up.sha(render.__file__) == up.RENDER_SHA
    assert up.sha(sync.__file__) == up.SYNC_SHA
    matrix = geometry.new_matrix(up, render, sync, preview=None)
    assert matrix.enabled


def test_geometry_proof_deduplication_reopen_and_binding_integrity():
    store = geometry.ContentStore(':memory:', up, render)
    try:
        proof = up.Reject('exact reason', 'exact_local_window', 'a'*64, 'A', 'tail', {'cue': 123.})
        a, b = up.key('pairA'), up.key('pairB')
        store.put('pair_cell', a, proof); store.put('pair_cell', b, proof)
        store.put('pair_cell', up.key('unknown'), None)
        store.flush()
        assert store.stats()['body_count'] == 2
        image = store.db.serialize()
    finally:
        store.close()
    reopened = geometry.ContentStore(':memory:', up, render)
    try:
        reopened.db.deserialize(image)
        assert reopened.get('pair_cell', a) == reopened.get('pair_cell', b) == proof
        assert reopened.get('pair_cell', up.key('unknown')) is None
        reopened.db.execute('UPDATE bindings SET witness=? WHERE binding=?', ('bad', a))
        reopened.db.commit()
        assert reopened.get('pair_cell', a) is geometry.MISS
        assert reopened.get('pair_cell', b) == proof
        calls = []
        memo = geometry.LocalMemo('pair_cell', 2, Counter(), reopened)
        assert memo.get(up.key('unknown'), lambda: calls.append(1)) is None
        assert calls == []
    finally:
        reopened.close()


def test_atomic_ordered_ladder_never_skips_an_attempt_or_restarts_it(tmp_path):
    Ladder = journal.ladder_adapter(strict_ladder.OrderedLadder)
    variants = [dict(rank=i+1, variant_id=str(i+1)*64, method='zhilin_power' if i < 3 else 'native_switch') for i in range(4)]
    path = tmp_path/'book.json'
    book = Ladder(path, variants, ('out', 'in'), build_id='portable-test')
    proof = lambda rank: dict(kind='exact_geometry', proof_sha256=str(rank)*64, variant_id=variants[rank-1]['variant_id'])
    notes = []
    try:
        with book.batch_prechecks():
            book.skip(1, proof(1)); book.note_after_commit(notes.append, 1)
            assert journal.read_fields(path, 'steps')['steps'] == {} and not notes
            with pytest.raises(strict_ladder.LadderProtocolError):
                book.skip(3, proof(3))
            book.skip(2, proof(2)); book.note_after_commit(notes.append, 2)
            assert not book.terminal_permitted()  # rank 3 is still unaccounted
            ticket = 'a'*64
            assert book.begin(3, ticket, {'candidate_sha256': ticket}, native_sha256='b'*64)
            assert notes == [1, 2]
            with pytest.raises(strict_ladder.LadderProtocolError):
                book.finish('service_failure', {}, seconds=1., actual_mix_started=False)
            book.finish('source_refused', {'passed': False, 'reason': 'synthetic'}, seconds=1.,
                        actual_mix_started=False, actual_source_started=True)
        assert book.terminal_permitted()
        saved = deepcopy(journal.read_state(path))
        assert saved['steps']['3']['audio_attempts'] == 1
    finally:
        book.journal.close()
    reopened = Ladder(path, variants, ('out', 'in'), build_id='portable-test')
    try:
        assert reopened.state == saved
        assert reopened.recheck_zero_attempt_prechecks({'changed_effective_inputs': True, 'new_context_sha256': 'c'*64}) == 2
        assert reopened.state['steps']['3'] == saved['steps']['3']
        with pytest.raises(strict_ladder.LadderProtocolError):
            reopened.recheck_zero_attempt_prechecks({'changed_effective_inputs': True, 'new_context_sha256': 'c'*64})
        with reopened.batch_prechecks():
            reopened.skip(1, proof(1)); reopened.skip(2, proof(2))
        assert reopened.terminal_permitted()
        assert journal.read_state(path)['steps']['3'] == saved['steps']['3']
    finally:
        reopened.journal.close()


def test_atomic_delta_rollback_replay_and_proof_corruption():
    base = journal.encode({'steps': {}, 'events': []})
    rows = [{'set': {'evidence': {'reason': 'same evidence '*64}}, 'remove': [], 'maps': {}, 'history': {}}]
    store = journal.Store.memory(base)
    try:
        prior = journal.sha(base)
        def stop(where):
            if where == 'before_commit':
                raise RuntimeError('simulated interrupted commit')
        with pytest.raises(RuntimeError, match='interrupted commit'):
            store.append(rows, sequence=0, previous=prior, failpoint=stop)
        assert store.head() == (0, prior) and store.replay(base)[0] == json.loads(base)
        seq, head = store.append(rows, sequence=0, previous=prior)
        assert seq == 1 and head != prior
        image = store.conn.serialize()
    finally:
        store.close()
    conn = sqlite3.connect(':memory:', isolation_level=None)
    conn.deserialize(image)
    reopened = journal.Store(conn)
    try:
        assert reopened.replay(base)[0]['evidence'] == rows[0]['set']['evidence']
        key = conn.execute('SELECT hash FROM proof LIMIT 1').fetchone()[0]
        conn.execute('UPDATE proof SET body=? WHERE hash=?', (b'invalid', key))
        with pytest.raises(journal.JournalIntegrityError):
            reopened.replay(base)
    finally:
        reopened.close()


def test_three_stream_receipt_rejects_any_changed_input_or_output():
    fields = effects.FIELDS
    inputs = {field: str(i+1)*64 for i, field in enumerate(fields)}
    outputs = {field: str(i+4)*64 for i, field in enumerate(fields)}
    pitch = dict(semitones=1, scope='whole source', explicit_diagnostic_selection=True,
                 streams=[dict(stream=k, input_sha256=inputs[k], output_sha256=outputs[k]) for k in fields])
    record = dict(id='source', provenance={'source_sha256': 'a'*64}, pitch_adjustment=pitch)
    prepared = {**{k: 'logical-'+k for k in fields}, 'provenance': {'pitch_adjustment': pitch},
                'diagnostic_edit_sha256': outputs['path']}
    receipt = [record, prepared, {'output_sha256': outputs, 'pitch': pitch}]
    tools = {'rubberband': 'pinned-tool'}
    key = effects.signature('pitch', 1, inputs, tools)
    assert effects.receipt_metadata('pitch', 1, inputs, tools, 'source', receipt, key)
    for field in fields:
        bad = {**inputs, field: 'f'*64}
        assert effects.receipt_metadata('pitch', 1, bad, tools, 'source', receipt, key) is None
        changed = deepcopy(receipt); changed[2]['output_sha256'][field] = 'f'*64
        assert effects.receipt_metadata('pitch', 1, inputs, tools, 'source', changed, key) is None
    assert effects.receipt_metadata('pitch', 1, inputs, tools, 'source', receipt, key,
                                    original_source_sha256='b'*64) is None


def test_learning_labels_censor_prechecks_and_service_failures():
    assert learning.labels({'disposition': 'precheck_skipped'}) == ('precheck_skipped', None)
    assert learning.labels({'disposition': 'service_blocked'}) == ('service_blocked', None)
    assert learning.labels({'disposition': 'switch_used'}) == ('terminal_choice', None)
    assert learning.labels({'disposition': 'mix_refused', 'actual_mix_started': True,
                            'checks': {'passed': False, 'evidence': {'stage': 'actual combined individual percussion front'}}}) == ('actual_measured_combined_front_refusal', False)
    assert learning.labels({'disposition': 'passed', 'actual_mix_started': True,
                            'checks': {'passed': True, 'pcm_sha256': 'a'*64}}) == ('actual_verified_mixed_pcm', True)
    assert learning.labels({'disposition': 'passed', 'checks': {'passed': True}}) == ('passed', None)


def test_original_246_rank_catalogue_has_exact_identity_and_terminal():
    doc = catalogue.load()
    nodes = doc['variants']
    assert strict_ladder.digest(nodes) == doc['sha256']
    assert [n['rank'] for n in nodes] == list(range(1,247))
    assert nodes[-1]['method'] == 'native_switch'
    assert all(n['method'] != 'native_switch' for n in nodes[:-1])
    assert all(n['maximum_attempts'] == 1 for n in nodes)
    assert {n['method'] for n in nodes[-5:-1]} == {'exact_varispeed_legacy','qualified_frequency_echo','qualified_percussion_loop_echo','qualified_foreground_vocal_echo'}


def test_v1_candidate_search_reuses_windows_and_preserves_order(monkeypatch):
    root = Path(__file__).resolve().parents[1]/'tools'/'transition_index_v1'
    monkeypatch.syspath_prepend(str(root))
    from candidate_survey import first_compatible_cues
    result, counts = first_compatible_cues(
        [1,2,3], [4,5,6], bad=lambda a,b: (a,b)==(2,4),
        check_outgoing=lambda a: 'fits' if a>1 else 'bad',
        check_incoming=lambda b: 'fits' if b==6 else 'bad')
    assert result == (2,6)
    assert counts['outgoing_checks'] == counts['incoming_checks'] == 2


def test_percussion_index_is_independent_of_decoder_block_boundaries():
    from tools.transition_pipeline_v2.percussion_index import scan
    rate = 8000
    audio = np.zeros((2*rate, 2), dtype=np.float32)
    for start in (5000,10000):
        pulse = np.sin(np.arange(400)*2*np.pi*100/rate)*np.exp(-np.arange(400)/100.)
        audio[start:start+400,:] = pulse[:,None]
    full=scan([audio],rate=rate,prepared_sha256='a'*64,window=512,hop=64)
    chunks=scan([audio[:4377],audio[4377:9800],audio[9800:]],rate=rate,prepared_sha256='a'*64,window=512,hop=64)
    assert full.frames == chunks.frames == len(audio)
    assert full.binding == chunks.binding
    assert len(full.samples)>0
    np.testing.assert_array_equal(full.samples, chunks.samples)
    np.testing.assert_array_equal(full.family, chunks.family)
    np.testing.assert_array_equal(full.strength, chunks.strength)
    projected=full.project([0,len(audio)],[0,2*len(audio)])
    assert projected['certified_backend_bound'] is False
    np.testing.assert_array_equal(projected['samples'],2*full.samples)
