"""The renderer's subdivision preview reads real PCM on both sides of a cue."""
from copy import deepcopy
import numpy as np
import pytest
import soundfile as sf

from superdj.pulse_map import handles, source_cells


def make_pair(tmp_path, meter=4, displacement=0):
    rate=16000
    length=meter*6*rate//2
    x=np.zeros((length+2*rate,2),np.float32)
    rng=np.random.default_rng(641)
    shifts=[]
    for i in range(6*meter*4):
        # Deliberately displaced second and fourth sixteenths. One rest.
        if i==5:
            shifts.append(None)
            continue
        n=(0,71,-6,-91)[i%4]
        shifts.append(n)
        start=rate+i*rate//8+n
        x[start:start+475]=rng.normal(0,.16,(475,2)).astype('float32')
    raw=tmp_path/'source.wav'
    prepared=tmp_path/'pre.wav'
    separated=tmp_path/'layer.wav'
    sf.write(raw,x,rate,subtype='FLOAT')
    sf.write(prepared,x[rate:-rate],rate,subtype='FLOAT')
    sf.write(separated,np.roll(x,displacement,axis=0),rate,subtype='FLOAT')
    with sf.SoundFile(raw) as f:
        context=handles(f,rate,rate+length,1.)
    mapping=[dict(beat=i,source_seconds=1+i*.5,output_seconds=i*.475) for i in range(6*meter+1)]
    warp=dict(anchors=[dict(source_frame=0,output_frame=0),
                       dict(source_frame=length,output_frame=round(length*.95))],
              trim_start_seconds=1.,input_output_beat_mapping={'head':mapping})
    return prepared,warp,{'head':{'path':str(separated)}},{'head':6*meter},rate,context,shifts


@pytest.mark.parametrize('meter',[3,4])
def test_all_cells_before_any_stretch(tmp_path,meter):
    p,w,e,n,r,context,shifts=make_pair(tmp_path,meter)
    frozen=deepcopy(w)
    data=source_cells(p,w,e,n,r,context=context,beats_per_bar=meter)
    assert data['trim_start_frame']==r and data['beats_per_bar']==meter
    report=data['roles']['head']
    assert all(report['stem_chunks'])
    assert len(report['cells'])==len(shifts)
    for slot,(row,delta) in enumerate(zip(report['cells'],shifts)):
        tick,frame,kind,dual,offset=row
        assert tick==slot*r//8
        if delta is None:
            assert not dual and frame is None and offset is None
        else:
            assert dual and frame==tick+delta and kind=='digital_start'
            assert abs(offset-.95*delta*1.e6/r)<.001
    assert report['check_projected_slots']==[i for i,v in enumerate(shifts) if v and abs(v)>60]
    assert w==frozen


def test_no_layer_no_correspondence_no_spurious_projection(tmp_path):
    p,w,e,n,r,context,_=make_pair(tmp_path,4,90)
    for source in (None,e,{'head':{'path':str(p)}}):
        report=source_cells(p,w,source,n,r,context=context)['roles']['head']
        assert not any(report['supported_per_division'])
        assert all(row[4] is None for row in report['cells'])
    w['anchors'][-1]['source_frame']-=1
    with pytest.raises(ValueError):
        source_cells(p,w,e,n,r,context=context)


def test_actual_clock_curvature_and_unknown_lag_on_reopened_deck(tmp_path):
    from superdj.pulse_transfer import observe_deck
    path,warp,evidence,n,rate,context,offsets = make_pair(tmp_path)
    native,_ = sf.read(path,dtype="float32",always_2d=True)
    clock = np.arange(len(offsets)+1)*1900
    clock[1::4] += 23
    clock[2::4] += 54
    clock[3::4] += 14
    result = source_cells(path,warp,evidence,n,rate,context=context,output_clocks={"head":clock})
    part = result["roles"]["head"]
    assert part["clock"] == "shared_phase"
    assert part["target_frames"] == clock[:-1].tolist()
    assert part["cells"][2][4] == pytest.approx((.95*offsets[2]-54)*1.e6/rate)
    deck = np.zeros((clock[-1],2),dtype="float32")
    for i,shift in enumerate(offsets):
        if shift is None or i==47:
            continue
        start = i*2000+shift
        target = clock[i]+(68 if i==17 else -2 if i==22 else 0)
        deck[target:target+475] = native[start:start+475]
    saved = tmp_path/"deck.wav"
    sf.write(saved,deck,rate,subtype="FLOAT")
    actual = observe_deck(path,saved,result,rate)["head"]
    assert actual["no_source_candidate"]==[5] and actual["no_distinct_match"]==[47]
    assert actual["check_slots"]==[17]
    assert {s:(d,t) for s,_,d,t,*_ in actual["measured"] if d} == {
        17:(68,4250.),22:(-2,-125.)}
    clock[12]+=1
    broken = source_cells(path,warp,evidence,n,rate,context=context,output_clocks={"head":clock})
    assert "unavailable" in broken["roles"]["head"]


@pytest.mark.parametrize("meter", [3,4])
def test_partial_layer_cannot_discard_the_rest_of_a_chunk(tmp_path, meter):
    p,w,e,n,r,context,shifts=make_pair(tmp_path,meter)
    layer, _ = sf.read(e["head"]["path"],dtype="float32",always_2d=True)
    # Five missing sixteenths and the last two. No zero padding.
    begin = r+5*r//8-100
    end = len(layer)-r-2*r//8
    partial = tmp_path/"partial.wav"
    sf.write(partial, layer[begin:end],r,subtype="FLOAT")
    evidence = {"head":dict(path=str(partial), source_start_seconds=begin/r)}
    result = source_cells(p,w,evidence,n,r,context=context,beats_per_bar=meter)
    report = result["roles"]["head"]
    assert report["partial_stem_chunks"] and not report["stem_chunks"][0]
    for j,(tick,frame,reason,dual,offset) in enumerate(report["cells"]):
        if j<6 or j>=len(shifts)-2:
            assert not dual and offset is None
        # A real short edge may lack sufficient context. It must not
        # invalidate all the other probes in either chunk.
        if 7<=j<len(shifts)-4:
            assert dual and frame==tick+shifts[j] and reason=="digital_start"
    assert sum(report["supported_per_division"])>=len(shifts)-11
    # Even a one-sample change of timeline cannot be supplied by rounding.
    evidence["head"]["source_start_seconds"] += .49/r
    skipped = source_cells(p,w,evidence,n,r,context=context,beats_per_bar=meter)
    assert not any(skipped["roles"]["head"]["supported_per_division"])
