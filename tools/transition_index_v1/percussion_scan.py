"""One streaming pass over the exact prepared source, for advisory indexing.

Band-transient candidates are observations, not semantic kick/snare/hihat
classifications. The existing reference-template extractor supplies trusted
event identities. No absence, flux strength or band label can veto audio.
"""
from collections import deque
import numpy as np
from local_index import Attack,AttackIndex,digest

def scan_prepared_blocks(blocks,*,prepared_sha256,rate,window=1024,hop=128):
    """Contiguous float blocks; at most one input block plus one FFT window.

    Centred frame labels locate an observed rise in the analysis window.
    No backend displacement bound is asserted. Caller owns decoder/admission.
    """
    if rate<8000 or not 0<hop<=window or window<256:raise ValueError('Invalid analysis grid')
    freqs=np.fft.rfftfreq(window,1/rate);bands=[(35,180,'bass_front_candidate'),(180,2200,'mid_front_candidate'),(2200,min(12000,rate/2),'high_front_candidate')]
    masks=[(freqs>=lo)&(freqs<hi) for lo,hi,_ in bands];taper=np.hanning(window)
    pending=np.empty(0,dtype=np.float64);offset=0;previous=None;history=[deque(maxlen=max(8,round(2*rate/hop)))for _ in bands];last=[-rate]*len(bands);events=[];total=0
    evidence=digest([prepared_sha256,rate,window,hop,'stream-band-rise-v1']);min_gap=round(.045*rate)
    for block in blocks:
        a=np.asarray(block)
        if a.ndim not in (1,2)or len(a)>rate*10 or not np.isfinite(a).all():raise ValueError('Invalid or oversized prepared PCM block')
        # Frequency flux uses channel-summed power, preserving anti-phase
        # stereo attacks. No stereo cancellation is created by mono averaging.
        if a.ndim==1:a=a[:,None]
        a=np.asarray(a,dtype=np.float64);total+=len(a)
        channels=a.shape[1]
        if pending.ndim==1:pending=np.empty((0,channels),dtype=np.float64)
        if pending.shape[1]!=channels:raise ValueError('Prepared channel geometry changed')
        data=np.concatenate((pending,a),axis=0);i=0
        while i+window<=len(data):
            spectrum=np.sum(np.abs(np.fft.rfft(data[i:i+window]*taper[:,None],axis=0))**2,axis=1)
            energy=np.array([np.log1p(spectrum[m].sum()) for m in masks]);frame=offset+i+window//2
            if previous is not None:
                flux=np.maximum(energy-previous,0)
                for j,value in enumerate(flux):
                    h=history[j]
                    if len(h)>=8:
                        med=float(np.median(h));mad=float(np.median(np.abs(np.asarray(h)-med)));threshold=max(.1,med+5*mad)
                        if value>threshold and frame-last[j]>=min_gap:
                            events.append(Attack(frame,None,bands[j][2],None,window//2,evidence,float(value),float(energy[j])));last[j]=frame
                    h.append(float(value))
            previous=energy;i+=hop
        pending=data[i:].copy();offset+=i
    result=AttackIndex(prepared_sha256,rate,events)
    return result,dict(frames_scanned=total,analysis_window=window,analysis_hop=hop,events=len(events),semantic_drum_identity_verified=False,hard_reject=False,scope='all detected band rises, not exhaustive percussion recognition')
