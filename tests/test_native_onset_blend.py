"""Canonical actual-mix identity adds checks without substituting ordinary gates."""
import numpy as np
import pytest

from superdj.native_onset_grid import causal_reference_band, reference_templates
from superdj.native_onset_blend import verify_canonical_blended_fronts
from superdj.percussion import _paired_front_audit, verify_blended_fronts


RATE=8000


def _native(seed=23):
    rng=np.random.default_rng(seed);centres=np.arange(.3,4.0,.4)
    native=np.zeros((round(4.5*RATE),2),dtype=np.float32)
    for i,centre in enumerate(centres):
        front=round(centre*RATE)-24;n=320
        pulse=rng.normal(size=n)*np.exp(-np.arange(n)/75.)*.08
        native[front:front+n,:]=pulse[:,None]
    return native,centres


def _warp(tmp_path,role,native,centres,legacy=False):
    filtered=causal_reference_band(native,RATE)
    full,indices=reference_templates(filtered,centres,kind='full');short,selected=reference_templates(filtered,centres,kind='initial')
    assert indices==selected==list(range(len(centres)))
    primary=tmp_path/f'{role}-canonical-full.npz';initial=tmp_path/f'{role}-canonical-short.npz'
    np.savez_compressed(primary,templates=full);np.savez_compressed(initial,templates=short)
    events=[{'beat':i,'source_seconds':float(t),'output_seconds':float(t)} for i,t in enumerate(centres)]
    source={'events':events,'canonical_front_attack_templates_path':str(primary),'canonical_initial_front_attack_templates_path':str(initial),
            'native_mixture_reference':{kind+suffix:list(range(len(centres))) for kind in ('canonical_primary','canonical_initial_front') for suffix in ('_visible_beats','_required_beats')}}
    if legacy:
        from superdj.kick_grid import attack_band
        old=attack_band(native,RATE,(100,1400))
        path=tmp_path/f'{role}-legacy.npz'
        np.savez_compressed(path,templates=np.asarray([old[round(t*RATE)-96:round(t*RATE)+360] for t in centres]))
        source.update(attack_templates_path=str(path),attack_band_hz=[100,1400])
    return {'source_kick_alignment':{role:source},'input_output_beat_mapping':{role:[{'output_seconds':0.}]}}


def _gains(native,side='out',*,split=False):
    return {f'{band}_{current}':np.full((len(native),1),
              (values if split else 1.) if current==side else 0.,dtype=np.float32)
            for current in ('in','out') for band,values in (('bass',.15),('mid',.8),('high',.35))}


def _late(native,seconds=.013):
    count=round(seconds*RATE);shifted=np.zeros_like(native);shifted[count:]=native[:-count]
    return shifted


def test_scalar_canonical_mix_measures_full_and_short_and_preserves_old_gate(tmp_path):
    native,centres=_native();warp=_warp(tmp_path,'tail',native,centres,legacy=True);other=np.zeros_like(native)
    corrected,report=verify_blended_fronts(native,RATE,warp,{},_gains(native),tmp_path,components={'tail':native,'head':other})
    assert np.array_equal(corrected,native)
    checks={check['role']:check for check in report['checks']}
    assert 'tail' in checks  # ordinary primary is still required/measured
    for role in ('tail:canonical_primary','tail:canonical_initial_front'):
        check=checks[role]
        assert check['observed_native_unique_events']==len(centres)
        assert check['required_source_seconds']==list(centres)
        assert check['maximum_error_seconds']<1e-9
        assert all(row['raw_mixture_identity_confirmed'] for row in check['recognized'])


def test_late_exact_own_front_cannot_be_hidden_by_louder_ontime_other(tmp_path):
    native,centres=_native();warp=_warp(tmp_path,'tail',native,centres)
    late=_late(native);head=native*5
    with pytest.raises(ValueError,match='misses the shared clock in its exact own contribution') as refused:
        verify_canonical_blended_fronts(late+head,RATE,warp,{},_gains(native),{'tail':late,'head':head})
    assert abs(refused.value.evidence['observed_delay_seconds']-.013)<1./RATE
    assert refused.value.evidence['source_failure_ownership_assigned'] is False


def test_unexplained_eligible_raw_late_is_not_discarded(tmp_path):
    native,centres=_native();warp=_warp(tmp_path,'tail',native,centres)
    with pytest.raises(ValueError,match='unexplained late or contradictory raw-mix identity'):
        verify_canonical_blended_fronts(_late(native),RATE,warp,{},_gains(native),None)


def test_known_exact_other_can_explain_raw_waveform_but_not_create_raw_identity(tmp_path):
    native,centres=_native();warp=_warp(tmp_path,'tail',native,centres)
    other=_late(native)*8;actual=native+other
    checks,_=verify_canonical_blended_fronts(actual,RATE,warp,{},_gains(native),{'tail':native,'head':other})
    for check in checks:
        assert len(check['recognized'])==len(centres)
        assert all(not row['raw_mixture_identity_confirmed'] and abs(row['delay_seconds'])<1e-9 for row in check['recognized'])
        assert len(check['raw_mixture_identity_ambiguities'])==len(centres)
        assert all(row['raw_timing_contradiction_retained'] and row['exact_mixture_reconstruction_verified'] for row in check['raw_mixture_identity_ambiguities'])
    with pytest.raises(ValueError,match='components do not reconstruct'):
        verify_canonical_blended_fronts(actual,RATE,warp,{},_gains(native),{'tail':native,'head':other*.5})


def test_canonical_short_routing_uncertainty_is_explicit_not_a_new_spectral_gate(tmp_path):
    native,centres=_native();warp=_warp(tmp_path,'tail',native,centres)
    # Native short signature unavailable in this altered known contribution.
    # The helper is deliberately separate; actual ordinary gates still apply.
    changed=np.zeros_like(native);other=np.zeros_like(native)
    with pytest.raises(ValueError,match='required scalar-routed same-event identity remains unverified'):
        verify_canonical_blended_fronts(changed,RATE,warp,{},_gains(native),{'tail':changed,'head':other})
    checks,gaps=verify_canonical_blended_fronts(changed,RATE,warp,{},_gains(native,split=True),{'tail':changed,'head':other})
    assert checks and all(check['coverage_minimum_matches']==0 and not check['recognized'] for check in checks)
    assert len(gaps)==2*len(centres)
    assert all('spectral/percussion' in row['status'] and row['ordinary_blend_gates_retained'] for row in gaps)


def test_canonical_24ms_has_to_be_exact_native_prefix(tmp_path):
    native,centres=_native();warp=_warp(tmp_path,'tail',native,centres)
    path=warp['source_kick_alignment']['tail']['canonical_initial_front_attack_templates_path']
    with np.load(path) as old:short=old['templates']+1e-3
    np.savez_compressed(path,templates=short)
    with pytest.raises(ValueError,match='same source event full and 24ms prefix'):
        verify_canonical_blended_fronts(native,RATE,warp,{},_gains(native),None)


def test_full_match_does_not_substitute_unverified_required_short(tmp_path,monkeypatch):
    import superdj.native_onset_blend as blend
    native,centres=_native();warp=_warp(tmp_path,'tail',native,centres)
    actual=blend.match_reference_templates
    def short_unknown(audio,rate,targets,templates,**options):
        if len(templates[0])==192:return [{'index':i,'time':t,'eligible':False} for i,t in enumerate(targets)]
        return actual(audio,rate,targets,templates,**options)
    monkeypatch.setattr(blend,'match_reference_templates',short_unknown)
    with pytest.raises(ValueError,match='required scalar-routed same-event identity') as exc:
        verify_canonical_blended_fronts(native,RATE,warp,{},_gains(native),{'tail':native,'head':np.zeros_like(native)})
    assert exc.value.evidence['role']=='tail:canonical_initial_front'


def test_two_eligible_but_different_timestamps_cannot_be_one_front(tmp_path,monkeypatch):
    import superdj.native_onset_blend as blend
    native,centres=_native();warp=_warp(tmp_path,'tail',native,centres)
    def inconsistent(audio,rate,targets,templates,**options):
        delay=-.002 if len(templates[0])==192 else .002
        return [{'index':i,'time':t+delay,'eligible':True,'template_correlation':.99,'alternative_peak_margin':.1} for i,t in enumerate(targets)]
    monkeypatch.setattr(blend,'match_reference_templates',inconsistent)
    with pytest.raises(ValueError,match='misses the shared clock in its exact own contribution') as exc:
        verify_canonical_blended_fronts(native,RATE,warp,{},_gains(native),{'tail':native,'head':np.zeros_like(native)})
    assert exc.value.evidence['role']=='tail:canonical_initial_front'


def test_short_only_late_is_retained_as_unresolved_not_measured_source_error(tmp_path,monkeypatch):
    import superdj.native_onset_blend as blend
    native,centres=_native();warp=_warp(tmp_path,'tail',native,centres)
    def short_only(audio,rate,targets,templates,**options):
        short=len(templates[0])==192
        return [{'index':i,'time':t+.008 if short else t,'eligible':short,'template_correlation':.99,
                 'alternative_peak_margin':.04} for i,t in enumerate(targets)]
    monkeypatch.setattr(blend,'match_reference_templates',short_only)
    checks,gaps=verify_canonical_blended_fronts(native,RATE,warp,{},_gains(native,split=True),{'tail':native,'head':np.zeros_like(native)})
    initial=next(check for check in checks if check['role']=='tail:canonical_initial_front')
    assert not initial['recognized'] and len(initial['native_unresolved_same_event_candidates'])==2*len(centres)
    assert all(abs(row['candidate_delay_seconds']-.008)<1e-9 for row in initial['native_unresolved_same_event_candidates'])
    assert len(gaps)==2*len(centres)


def test_pair_gate_includes_exact_own_timing_alongside_raw_timing():
    checks=[{'role':'tail:canonical_initial_front','recognized':[{'seconds':1.,'delay_seconds':.001,
              'paired_timing_delays_seconds':[.001,.0025]}]},
            {'role':'head:canonical_initial_front','recognized':[{'seconds':1.,'delay_seconds':-.001}] }]
    # Using just the two raw reported times would yield a misleading pass.
    with pytest.raises(ValueError,match='paired percussion attacks') as exc:_paired_front_audit(checks,RATE)
    assert exc.value.evidence['maximum_pair_error_seconds']==.0035
