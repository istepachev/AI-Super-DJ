"""Source timing, held-out structural beats and variable tempo."""

import numpy as np
import pytest

from superdj import native_onset_grid as grid


@pytest.mark.parametrize('meter',[3,4])
def test_constant_source_requires_independent_meter_and_variable_not_invented(meter):
    # Ordinary source-only synthetic pattern with actual front and later body,
    # structural changes every four bars. No music/renderer used.
    sr=12000;n=144;period=.5;start=.21;length=round((start+n*period+.2)*sr);a=np.zeros(length,dtype=np.float32)
    for i in range(n):
        at=round((start+period*i)*sr);q=np.arange(80)/sr
        a[at:at+80]+=(.62*np.sin(2*np.pi*950*q)*np.exp(-q*330)).astype(np.float32)
        lo=at+round(.017*sr);q=np.arange(1000)/sr;a[lo:lo+1000]+=(.8*np.sin(2*np.pi*75*q)*np.exp(-q*37)).astype(np.float32)
        body=at+round(.10*sr);q=np.arange(round(.34*sr))/sr;f=(150,225,330,440)[(i//(4*meter))%4]
        a[body:body+len(q)]+=(.08*np.sin(2*np.pi*f*q)).astype(np.float32)
    old=[start+i*period+.020 for i in range(n)];downs=old[::meter]
    result=grid.review_source(a,sr,old,downs,120.,source_sha256='x'*64,beats_per_bar=meter)
    assert result['status']==grid.CONFIRMED
    assert result['downbeat_indices']==list(range(0,n+1,meter))
    assert result['meter_evidence'][f'phase_mod{meter}']==0
    info={'status':'model_predicted','human_reviewed':False,'metrical_decode':{'accepted':True,'meter':meter}}
    b,d,g,diag,saved=grid.apply_model_review(result,old,downs,info,{'confidence':.9})
    assert saved['auto_applied'] and diag['meter']==meter and d==b[::meter]
    rec={'beats':b,'downbeats':d,'grid_status':'model_predicted','grid':{**g,**diag},
        'provenance':{'source_sha256':'x'*64},'native_onset_grid':saved}
    assert grid.confirmed_record(rec)
    rec['grid']['meter']=7-meter
    assert not grid.confirmed_record(rec)
    incompatible={**info,'metrical_decode':{'accepted':True,'meter':7-meter}}
    assert not grid.apply_model_review(result,old,downs,incompatible,{'confidence':.9})[-1]['auto_applied']
    # One final grid quarter occurs in deliberate silent tail; it is a useful
    # inferred ordinal, explicitly not a measured physical kick.
    assert len(result['corrected_beat_samples'])==n+1 and abs(result['source_clock_period_seconds']-.5)<.0001
    assert result['coverage']['heldout_supported_within_3ms']>=8
    assert not result['observations'][-1]['source_primary_observed']
    assert all(r['raw_front_sample'] is not None for r in result['observations'] if r['source_primary_observed'])
    unsupported=grid.review_source(a,sr,old,downs,120.,source_sha256='x'*64,model_meter_accepted=False)
    assert unsupported['status']=='unconfirmed' and not unsupported.get('corrected_beat_samples')


def test_variable_source_not_forced_onto_constant_clock():
    sr=12000;n=100;times=[.2]
    for i in range(n-1):times.append(times[-1]+.45+.10*i/(n-2))
    audio=np.zeros(round((times[-1]+.3)*sr),dtype=np.float32)
    for i,t in enumerate(times):
        at=round(t*sr);x=np.arange(80)/sr;audio[at:at+80]+=(.60*np.sin(2*np.pi*950*x)*np.exp(-x*300)).astype(np.float32)
        start=at+round(.018*sr);x=np.arange(800)/sr;audio[start:start+800]+=(.8*np.sin(2*np.pi*75*x)*np.exp(-x*38)).astype(np.float32)
    result=grid.review_source(audio,sr,times,times[::4],120.,source_sha256='y'*64)
    assert result['status']=='unconfirmed' and not result.get('auto_applied') and not result.get('corrected_beat_samples')
