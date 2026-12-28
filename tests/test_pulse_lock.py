from copy import deepcopy

import numpy as np
import pytest
import soundfile as sf

from superdj.pulse_lock import refine_interior
from superdj.pulse_transfer import observe_deck


def scene(root, rate):
    step = round(rate*.15)
    guides = [i*step for i in range(16)]
    x = np.zeros((16*step,2),dtype=np.float32)
    deck = x.copy()
    rng = np.random.default_rng(1793)
    moves = {1:1, 2:-round(.0029*rate), 3:3, 4:2, 5:round(.004*rate),
             6:3, 7:1, 9:5, 11:2, 15:-2}
    cells = []
    for i,guide in enumerate(guides):
        native = guide + (round(.002*rate) if i==9 else 0)
        target = guide+moves.get(i,0)
        burst = rng.normal(0,.10,size=(round(rate*.026),2)).astype('float32')
        x[native:native+len(burst)] = burst
        deck[target:target+len(burst)] = burst
        kind = 'dual_band_rise' if i==7 else 'digital_start'
        cells.append([guide,native,kind,i!=6,(native-guide)*1.e6/rate])
    src, dst, fg = (root/(k+".wav") for k in ("source","rendered","foreground"))
    for path, pcm in ((src,x),(dst,deck),(fg,deck*.5)):
        sf.write(path,pcm,rate,subtype='FLOAT')
    report = dict(rate=rate,divisions=4,roles={'head':dict(
        clock='shared_phase',target_frames=guides,cells=cells)})
    audit = dict(measured=[dict(role='head',beat=1,view='primary',delay_seconds=2/rate)],
                 maximum_measured_drift_seconds=2/rate)
    warp = dict(source_subdivisions=report, rendered_subdivisions=observe_deck(src,dst,report,rate),
                source_kick_alignment={'head':dict(events=[dict(beat=1)])},
                post_render_transient_audit={'final':deepcopy(audit)},
                input_output_beat_mapping={'head':[dict(output_seconds=len(x)/rate)]})
    clip = dict(audio_path=str(dst),aligned_vocal_path=str(fg),output_frames=len(x),warp=warp)
    return clip, src, dst, fg, x, deck, guides, audit


@pytest.mark.parametrize('rate',[44100,48000,96000])
def test_residuals_in_all_three_inner_positions_but_never_unknown_or_native_swing(tmp_path,rate):
    clip,src,dst,fg,x,deck,g,audit=scene(tmp_path,rate)
    refine_interior(clip,src,rate,lambda *args:audit)
    warp=clip['warp']
    actual=sf.read(dst,dtype='float32')[0]
    assert np.array_equal(actual*.5,sf.read(fg,dtype='float32')[0])
    changes={e['slot']for e in warp['verified_interior_translations']['events']}
    assert changes=={1,2,3,11,15}
    assert np.array_equal(x,sf.read(src,dtype='float32')[0])
    radius=round(.017*rate)
    for i,frame in enumerate(g):
        region=slice(max(0,frame-radius),frame+radius)
        assert np.array_equal(actual[region], (x if i in changes else deck)[region])
    for i,_,delta,*_ in warp['rendered_subdivisions']['head']['measured']:
        if i in changes:
            assert delta==0


@pytest.mark.parametrize('which',['lost','changed','exception','manual','missing','file'])
def test_source_primary_witness_and_original_music_are_protected(tmp_path,which):
    rate=48000
    clip,src,dst,fg,x,deck,g,audit=scene(tmp_path,rate)
    if which=='manual':
        clip['human_reviewed']=True
    if which=='missing':
        clip['warp']['source_subdivisions']['roles']['head']['clock']='quarter_interpolation'
    if which=='file':
        sf.write(fg,deck[:200],rate,subtype='FLOAT')
    def check(*args):
        if which=='exception':
            raise RuntimeError("audit stopped")
        if which=='lost':
            return dict(audit,measured=[])
        if which=='changed':
            return dict(audit,measured=[dict(audit['measured'][0],delay_seconds=-2/rate)])
        pytest.fail("Unapproved operation")
    before = [sf.read(p,dtype='float32')[0]for p in (src,dst,fg)]
    frozen = deepcopy(clip)
    if which=='exception':
        with pytest.raises(RuntimeError,match='audit stopped'):
            refine_interior(clip,src,rate,check)
    else:
        refine_interior(clip,src,rate,check)
    assert frozen==clip
    for path,pcm in zip((src,dst,fg),before):
        assert np.array_equal(sf.read(path,dtype='float32')[0],pcm)
