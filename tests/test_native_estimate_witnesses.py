"""A historical body witness must not become a causal quarter or disappear."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from superdj import native_onset_estimate_witness as witness
from superdj.kick_grid import attack_band,template_attack_rows
from superdj.percussion import _paired_front_audit


RATE=8000


def _fixture(tmp_path,monkeypatch,*,prepared_shift=0.,prepared_silence=False):
    rng=np.random.default_rng(23);clock=np.arange(.5,6.1,.5);offset=.026
    native=np.zeros((round(6.6*RATE),2),dtype=np.float32)
    # A short independent broadband body; the historical low-band transform
    # establishes its unique identity, not a synthetic detection label.
    for t in clock:
        at=round((t+offset)*RATE)-24;n=440;x=rng.normal(size=n)*np.exp(-np.arange(n)/120.)*.15
        native[at:at+n]=x[:,None]
    prepared=np.zeros_like(native) if prepared_silence else native.copy()
    if prepared_shift:
        shift=round(prepared_shift*RATE);prepared[:shift]=0.;prepared[shift:]=native[:-shift]
    original=tmp_path/'original.wav';stem=tmp_path/'stem.wav';clip=tmp_path/'clip.wav'
    for path,audio in ((original,native),(stem,native),(clip,prepared)):sf.write(path,audio,RATE,subtype='FLOAT')
    mapping=[{'beat':i,'source_seconds':float(t),'output_seconds':float(t)} for i,t in enumerate(clock)]
    warp={'anchors':[{'source_frame':0,'output_frame':0},{'source_frame':len(native),'output_frame':len(native)}],
          'trim_start_seconds':0.,'trim_end_seconds':len(native)/RATE,'input_output_beat_mapping':{'tail':mapping}}
    # One physical recovered bass candidate not in the primary event list.
    monkeypatch.setattr(witness,'_historical_candidates',lambda audio,rate,centres,legacy: ([{'index':3,'time':centres[3]+offset,'eligible':True}],{'route':'historical fixture candidate'}))
    original_reads=[]
    def original_band(source):
        original_reads.append(source['original_source_path']);return attack_band(native,RATE,(35,180))
    monkeypatch.setattr(witness,'_original_band',original_band)
    evidence={'path':str(stem),'source_start_seconds':0.,'original_source_path':str(original),
              'original_source_sha256':'test-exact-original','original_source_sample_rate':RATE,'original_source_frames':len(native),
              'decoder_executable':'fixture-decoder'}
    source={'events':[{'beat':i}for i in range(1,len(clock)-1)if i!=4]}
    return native,prepared,clip,warp,evidence,source,original_reads


def _retain(tmp_path,monkeypatch):
    native,prepared,clip,warp,evidence,source,reads=_fixture(tmp_path,monkeypatch)
    original=deepcopy(warp);primary=deepcopy(source['events'])
    result=witness.retain_estimated_native_witnesses(clip,warp,RATE,'tail',evidence,source,prepared_audio=prepared)
    assert warp==original and source['events']==primary and len(reads)==1
    assert result is source['native_estimate_witnesses']
    assert result['required_mixture_beats']==[4] and result['required_estimated_beats']==[4]
    assert len(result['events'])==1
    warp['source_kick_alignment']={'tail':source}
    return native,clip,warp,evidence,source


def test_historical_recovery_stays_independent_of_primary_grid_and_exact_retry(tmp_path,monkeypatch):
    native,clip,warp,evidence,source=_retain(tmp_path,monkeypatch);record=source['native_estimate_witnesses'];event=record['events'][0]
    assert event['beat']==4 and event['witness_only']
    assert event['source_body_offset_seconds']==pytest.approx(.026)
    assert event['output_seconds']-event['canonical_grid_output_seconds']==pytest.approx(.026)
    assert event['source_witness']['original_mixture_reference']['native_unique']
    paths={name:record[name] for name in ('native_estimate_mixture_templates_path','native_estimate_estimated_templates_path')}
    second=witness.retain_estimated_native_witnesses(clip,warp,RATE,'tail',evidence,source,prepared_audio=native)
    assert {name:second[name] for name in paths}==paths
    assert not list(Path(clip).parent.glob('*.partial'))
    # Later backend map correction cannot reinterpret the already-bound body.
    warp['anchors'][1]['output_frame']+=1024
    assert source['native_estimate_witnesses']['events'][0]['output_seconds']==event['output_seconds']


def test_unknown_bass_candidate_never_becomes_a_required_identity(tmp_path,monkeypatch):
    _,prepared,clip,warp,evidence,source,reads=_fixture(tmp_path,monkeypatch,prepared_silence=True)
    report=witness.retain_estimated_native_witnesses(clip,warp,RATE,'tail',evidence,source,prepared_audio=prepared)
    assert report['executed'] and len(report['unknown_candidates'])==1 and not report['events']
    assert not report['required_mixture_beats'] and not report['required_estimated_beats'] and not reads


def test_independently_late_old_estimate_does_not_get_dropped(tmp_path,monkeypatch):
    from superdj.timing_safety import SourceWindowFailure
    _,prepared,clip,warp,evidence,source,_=_fixture(tmp_path,monkeypatch,prepared_shift=.012)
    with pytest.raises(SourceWindowFailure,match='Recognized historical native bass reference contradicts'):
        witness.retain_estimated_native_witnesses(clip,warp,RATE,'tail',evidence,source,prepared_audio=prepared)


def test_original_ambiguity_cannot_erase_old_independently_known_prepared_witness(tmp_path,monkeypatch):
    native,prepared,clip,warp,evidence,source,_=_fixture(tmp_path,monkeypatch)
    monkeypatch.setattr(witness,'_original_band',lambda _source:np.zeros(len(native)))
    report=witness.retain_estimated_native_witnesses(clip,warp,RATE,'tail',evidence,source,prepared_audio=prepared)
    assert report['required_mixture_beats']==[4] and report['required_estimated_beats']==[4]
    assert not report['events'][0]['source_witness']['original_mixture_reference']['native_unique']


def test_independently_measured_original_contradiction_refuses(tmp_path,monkeypatch):
    from superdj.timing_safety import SourceWindowFailure
    native,prepared,clip,warp,evidence,source,_=_fixture(tmp_path,monkeypatch)
    late=np.zeros_like(native);shift=round(.012*RATE);late[shift:]=native[:-shift]
    monkeypatch.setattr(witness,'_original_band',lambda _source:attack_band(late,RATE,(35,180)))
    with pytest.raises(SourceWindowFailure,match='original historical bass witness contradicts'):
        witness.retain_estimated_native_witnesses(clip,warp,RATE,'tail',evidence,source,prepared_audio=prepared)


def test_witness_deck_keeps_mapped_body_and_does_not_vote_primary(tmp_path,monkeypatch):
    native,_,_,_,source=_retain(tmp_path,monkeypatch)
    good=witness.audit_native_estimate_witnesses(native,RATE,0,source)
    assert not good['unverified'] and len(good['measured'])==2
    assert {row['view'] for row in good['measured']}=={'native_estimate_mixture','native_estimate_estimated'}
    assert all(row['witness_only'] and abs(row['delay_seconds'])<1e-8 for row in good['measured'])
    assert all(row['expected_seconds']-row['canonical_grid_output_seconds']==pytest.approx(.026) for row in good['measured'])
    delayed=np.zeros_like(native);shift=round(.012*RATE);delayed[shift:]=native[:-shift]
    late=witness.audit_native_estimate_witnesses(delayed,RATE,0,source)
    assert len(late['measured'])==2 and all(abs(row['delay_seconds']-.012)<1./RATE for row in late['measured'])
    checks=[{'role':'tail:native_estimate_mixture','witness_only':True,'recognized':[{'seconds':1.,'delay_seconds':.010}]},
            {'role':'head','recognized':[{'seconds':1.,'delay_seconds':0.}]}]
    assert _paired_front_audit(checks,RATE)['coincident_source_beats']==0


def test_actual_body_witness_cannot_be_hidden_by_louder_other_deck(tmp_path,monkeypatch):
    native,_,warp,_,_=_retain(tmp_path,monkeypatch)
    gains={'bass_out':np.ones((len(native),1)), 'bass_in':np.ones((len(native),1))}
    # Overlap starts at first clock; slice actual mixed PCM to that local origin.
    first=round(warp['input_output_beat_mapping']['tail'][0]['output_seconds']*RATE)
    correct=native[first:];gains={k:v[first:] for k,v in gains.items()};zero=np.zeros_like(correct)
    good=witness.verify_native_estimate_blended_witnesses(correct,RATE,warp,{},gains,{'tail':correct,'head':zero})
    assert len(good)==2 and all(check['witness_only'] for check in good)
    delayed=np.zeros_like(correct);shift=round(.012*RATE);delayed[shift:]=correct[:-shift]
    other=correct*7
    with pytest.raises(ValueError,match='misses mapped body timing in its exact own PCM') as refused:
        witness.verify_native_estimate_blended_witnesses(delayed+other,RATE,warp,{},gains,{'tail':delayed,'head':other})
    assert refused.value.evidence['witness_only'] and refused.value.evidence['source_failure_ownership_assigned'] is False


def test_full_percussion_verification_keeps_ordinary_and_independent_witness_views(tmp_path,monkeypatch):
    from superdj.percussion import verify_blended_fronts
    native,_,warp,_,source=_retain(tmp_path,monkeypatch)
    events=[dict(p) for p in warp['input_output_beat_mapping']['tail'][1:-1] if p['beat']!=4]
    signal=attack_band(native,RATE,(100,1400));arrays=witness._templates(signal,[e['source_seconds'] for e in events])
    path=tmp_path/'ordinary.npz';np.savez_compressed(path,templates=arrays)
    source.update(events=events,attack_templates_path=str(path),attack_band_hz=[100,1400])
    first=round(warp['input_output_beat_mapping']['tail'][0]['output_seconds']*RATE);correct=native[first:];zero=np.zeros_like(correct)
    gains={f'{band}_{side}':np.full((len(correct),1),1. if side=='out'else 0.) for side in ('out','in')for band in ('bass','mid','high')}
    result,report=verify_blended_fronts(correct,RATE,warp,{},gains,tmp_path,components={'tail':correct,'head':zero})
    assert np.array_equal(result,correct)
    checks={check['role']:check for check in report['checks']}
    assert set(checks)=={'tail','tail:native_estimate_mixture','tail:native_estimate_estimated'}
    assert len(checks['tail']['recognized'])==len(events)
    assert all(checks[view]['witness_only'] for view in ('tail:native_estimate_mixture','tail:native_estimate_estimated'))


def test_compact_matching_formula_matches_historical_original_audio_match(tmp_path,monkeypatch):
    native,_,_,_,_,_,_=_fixture(tmp_path,monkeypatch)
    centres=[1.026,1.526,2.026]
    band=attack_band(native,RATE,(35,180));templates=witness._templates(band,centres)
    old=template_attack_rows(native,RATE,centres,templates,minimum_correlation=.90,attack_band_hz=(35,180))
    new=witness._rows_on_band(band,centres,templates)
    assert [{k:v for k,v in row.items()if k!='index'} for row in old]==new
