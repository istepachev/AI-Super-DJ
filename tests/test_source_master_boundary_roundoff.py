"""Real PCM boundary regression: a float timestamp is not an extra sample."""
import numpy as np
import pytest
import soundfile as sf
from superdj.integrity import verify_master_rhythm


def fixture(tmp_path,prior,shift=0):
 rate=8000;audio=np.zeros((4*rate,2));rng=np.random.default_rng(72)
 for second in (1,2):
  pulse=rng.normal(0,.12,640)*np.exp(-np.arange(640)/110)
  audio[second*rate:second*rate+len(pulse),:]=pulse[:,None]
 sf.write(tmp_path/'reference.wav',audio,rate,subtype='FLOAT')
 sf.write(tmp_path/'master.wav',np.roll(audio*.75,shift,axis=0),rate,subtype='FLOAT')
 tracks=[]
 for identity,role,second in [('a','tail',1.),('b','head',2.)]:
  audit=dict(maximum_measured_drift_seconds=prior,measured=[dict(role=role,grid_output_seconds=second,delay_seconds=prior)])
  tracks.append(dict(id=identity,set_start_seconds=0.,warp=dict(post_render_transient_audit=dict(final=audit))))
 return dict(tracks=tracks,transitions=[dict(tempo_technique='shared_phase_sync',**{'from':'a','to':'b'},set_start_frame=0,set_end_frame=len(audio))])


@pytest.mark.parametrize('prior',[.003,.0030000000000001137])
def test_exact_source_boundary_survives_a_gain_only_master(tmp_path,prior):
 rendered=fixture(tmp_path,prior)
 result=verify_master_rhythm(tmp_path/'reference.wav',tmp_path/'master.wav',rendered)
 assert result['verified'] and result['transitions'][0]['verified_events']==2
 assert result['transitions'][0]['maximum_additional_delay_seconds']==0


def test_real_source_detector_sample_excess_still_blocks_delivery(tmp_path):
 rendered=fixture(tmp_path,.003+1/8000)
 with pytest.raises(ValueError,match='passing acoustic audit'):
  verify_master_rhythm(tmp_path/'reference.wav',tmp_path/'master.wav',rendered)


def test_real_master_detector_sample_excess_still_blocks_delivery(tmp_path):
 rendered=fixture(tmp_path,.0030000000000001137,shift=1)
 with pytest.raises(ValueError,match='clock tolerance'):
  verify_master_rhythm(tmp_path/'reference.wav',tmp_path/'master.wav',rendered)
