"""Native physical family matching on bounded synthesised stereo fixtures."""
from pathlib import Path
import sys
from fractions import Fraction

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'/'transition_pipeline_v2'))
from attack_sample_match import index_native_family,compare_rendered_family
from attack_timing_exact import IntegerFrameMap


def _source(centres):
    a=np.zeros((110000,2),np.float32)
    rng=np.random.default_rng(1106)
    pulse=rng.normal(0,.4,720)*np.hanning(720)
    for c in centres:
        a[c-180:c+540,0]=pulse
        # This intentional anti-phase transient cannot be picked up by a
        # mono sum. The independent stereo matcher preserves its evidence.
        a[c-180:c+540,1]=-pulse
    return a


def test_precise_native_relative_positions_and_uncertainty():
    centres=(24001,48007,71984)
    a=_source(centres)
    candidates={1:23999,2:48039,3:71972,4:96000,5:0}
    idx=index_native_family(a,48000,native_candidates=candidates,reference_source_frame=centres[0],
                            source_digest='fixture-A',family='known transient',attack_band_hz=(1800,3200))
    assert dict(idx.observed)==dict(zip((1,2,3),centres))
    assert idx.audit[-1]['status']=='UNKNOWN' and idx.audit[-2]['status']=='UNKNOWN'
    assert not idx.template.flags.writeable
    image=idx.project(IntegerFrameMap((0,len(a)),(0,len(a)*2)))
    assert image[2]==Fraction(96014) and 4 not in image
    idx2=index_native_family(a,48000,native_candidates={1:23999},reference_source_frame=centres[0],
                             source_digest='fixture-A',family='known transient',attack_band_hz=(1800,3200))
    assert idx.cache_key!=idx2.cache_key


def test_detect_real_shift_to_single_sample_independent_of_source_rounding():
    native=(24001,48007,71984);a=_source(native);physical=(24005,48008,71983)
    idx=index_native_family(a,48000,native_candidates=dict(enumerate(native)),
                            reference_source_frame=native[0],source_digest='fixture-B',family='front')
    b=_source(physical)
    expected={0:Fraction(24001,1),1:Fraction(96015,2),2:Fraction(71984,1),3:96000}
    report=compare_rendered_family(idx,b,expected)
    assert [r['frame'] for r in report['rows'] if r['status']=='OBSERVED']==list(physical)
    assert [r['offset_frames'] for r in report['rows'] if r['status']=='OBSERVED']==[4,.5,-1]
    assert report['maximum_observed_error_seconds']==pytest.approx(4/48000)
    assert not report['hard_veto_supported'] and not report['all_expected_observed'] and report['requires_stock_audio_checks']


def test_global_origin_keeps_native_absolute_source_coordinates():
    native=(24001,48007,71984);a=_source(native);offset=120012
    idx=index_native_family(a,48000,native_candidates={1:native[0]+offset,2:native[1]+offset},
                            reference_source_frame=native[0]+offset,source_origin_frame=offset,
                            source_digest='fixture-C',family='front')
    assert dict(idx.observed)=={1:native[0]+offset,2:native[1]+offset}
    assert idx.project(IntegerFrameMap((0,len(a)),(0,len(a)*2)),map_source_origin_frame=offset,
                       output_origin_frame=103)=={1:2*native[0]+103,2:2*native[1]+103}
    report=compare_rendered_family(idx,a,dict(idx.observed),output_origin_frame=offset,
                                   native_source_pcm=a,native_source_origin_frame=offset,native_source_digest='fixture-C')
    assert report['maximum_observed_error_seconds']==0
    assert all(r['template_scope']=='matching individual native event' for r in report['rows'])
    with pytest.raises(ValueError,match='native PCM identity'):
        compare_rendered_family(idx,a,dict(idx.observed),output_origin_frame=offset,native_source_pcm=a,
                                native_source_origin_frame=offset,native_source_digest='different PCM')
