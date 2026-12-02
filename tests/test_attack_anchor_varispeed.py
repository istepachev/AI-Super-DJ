"""Bounded in-memory verification; no files or audio playback produced."""
from pathlib import Path
import sys
from fractions import Fraction
import math

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'/'transition_pipeline_v2'))
from attack_timing_exact import IntegerFrameMap
from attack_anchor_varispeed import (make_plan, inverse_coordinates,
    render_varispeed, native_master_overlap, varispeed_from_warp)
from superdj.timing_safety import initialize_rate_reference


def test_exact_inverse_maps_integer_anchors_and_fractional_positions():
    plan=make_plan(IntegerFrameMap((0,13000,25501),(0,12000,24000)),48000,
                   explicit_pitch_change=True)
    q,r,d=inverse_coordinates(plan,11999,12003)
    image=[Fraction(int(a))+Fraction(int(b),int(c)) for a,b,c in zip(q,r,d)]
    assert image==[Fraction(11999*13,12),Fraction(13000),
                   Fraction(13000)+Fraction(12501,12000),
                   Fraction(13000)+Fraction(2*12501,12000)]
    assert plan.report()['maximum_pitch_cents']==pytest.approx(1200*math.log2(13/12))
    assert not plan.report()['pitch_preserved'] and not plan.report()['acoustic_alignment_verified']


def test_explicit_pitch_permission_and_rate_bounds():
    m=IntegerFrameMap((0,1300),(0,1200))
    with pytest.raises(ValueError,match='explicit permission'):
        make_plan(m,48000)
    with pytest.raises(ValueError,match='approved playback-rate'):
        make_plan(m,48000,explicit_pitch_change=True,approved_rate_bounds=(.95,1.05))
    with pytest.raises(ValueError,match='sample zero'):
        make_plan(IntegerFrameMap((2,202),(0,200)),48000,explicit_pitch_change=True)


def test_identity_is_sample_identical_and_preserved_master():
    a=np.random.default_rng(19).normal(0,.2,size=(2048,2)).astype('float32')
    plan=make_plan(IntegerFrameMap((0,1024,2048),(0,1024,2048)),48000,
                   explicit_pitch_change=True)
    assert np.array_equal(a,render_varispeed(a,plan,block_frames=101))
    master,follower=native_master_overlap((500,24000,48000),(650,24750,49000),48000,
                                           explicit_pitch_change=True)
    assert master.source==master.output==(0,23500,47500)
    assert follower.frame_map.source==(0,24100,48350)
    assert follower.frame_map.output==master.output


def test_symmetric_smooth_native_attacks_land_on_physical_integer_anchors():
    source=(0,4000,8370,12370,17370)
    output=(0,3911,8144,11901,16875)
    plan=make_plan(IntegerFrameMap(source,output),48000,explicit_pitch_change=True)
    i=np.arange(source[-1]);a=np.zeros((len(i),2),np.float32)
    for x in source[1:-1]:
        pulse=np.exp(-((i-x)/14)**2).astype(np.float32)
        a[:,0]+=pulse;a[:,1]+=.8*pulse
    out=render_varispeed(a,plan,block_frames=711)
    assert len(out)==output[-1]
    for y in output[1:-1]:
        assert y-24+np.argmax(out[y-24:y+25,0])==y
    assert np.max(abs(out[:,1]-.8*out[:,0]))<2e-7
    assert np.allclose(out,render_varispeed(a,plan,block_frames=2048),atol=1e-7)


def test_compression_reduces_alias_input_while_preserving_in_band():
    sr=48000;n=26000;i=np.arange(n)
    a=np.column_stack((np.sin(2*np.pi*1000/sr*i),np.sin(2*np.pi*23850/sr*i))).astype(np.float32)
    plan=make_plan(IntegerFrameMap((0,n),(0,24000)),sr,explicit_pitch_change=True)
    out=render_varispeed(a,plan)
    rms=np.sqrt(np.mean(out[512:-512]**2,axis=0))
    assert rms[0]>.70 and rms[1]<.02


def test_warp_adapter_keeps_original_reference_and_requires_intended_rate_audit():
    anchors=[dict(source_frame=x,output_frame=y) for x,y in zip((0,1000,2000),(0,990,1990))]
    w={'anchors':anchors,'output_frames':1990,'input_output_beat_mapping':{}}
    a=np.ones((2000,2),np.float32)*.2
    with pytest.raises(ValueError,match='immutable intended'):
        varispeed_from_warp(a,w,48000,explicit_pitch_change=True)
    initialize_rate_reference(w,48000)
    out,audit=varispeed_from_warp(a,w,48000,explicit_pitch_change=True)
    assert np.allclose(out,.2,atol=1e-6)
    assert audit['stock_rate_audit']['passed']
    assert 'actual_timing_rate_audit' not in w
    with pytest.raises(ValueError,match='map does not cover|Map does not cover'):
        varispeed_from_warp(a,{**w,'output_frames':1991},48000,explicit_pitch_change=True)
