"""An explicitly selected beat-sliced PERCUSSION LOOP, not ordinary deck repair.

Outputs a wet high-frequency rhythmic effect only. The native dry tracks are
unchanged. Repeat a real supported source phrase on the exact integer target
clock; make sub-beat length adjustments at quiet seams, never resample attacks.
"""
import numpy as np
from scipy.signal import butter,sosfiltfilt,correlate
from superdj.loops import assess_join

def _native_template_rows(band,centres,templates,sr):
    """Independent extra high-band check at the physical sample rate.

    At 8 kHz a one-frame offset at 3 kHz is almost half a turn; rounding
    a source and an output centre independently can falsely lose waveform
    identity. Keep the original correlation/uniqueness/position bounds,
    but assess the actual 48 kHz samples and their integer positions.
    The separate original combined low-band audit is unchanged.
    """
    pre=round(.012*sr);search=round(.035*sr);rows=[]
    for target,t in zip(centres,templates):
        a=target-pre-search;b=a+len(t)+2*search
        if a<0 or b>len(band):rows.append({'eligible':False});continue
        x=band[a:b];cross=correlate(x,t,mode='valid',method='fft');power=np.r_[0.,np.cumsum(x*x)];power=power[len(t):]-power[:-len(t)];t_power=float(np.dot(t,t));scores=np.zeros_like(cross);valid=power>max(float(np.max(power))*1e-12,1e-24)
        if t_power<=1e-24:rows.append({'eligible':False});continue
        scores[valid]=np.clip(cross[valid]/np.sqrt(power[valid]*t_power),-1.,1.);peak=int(np.argmax(scores));outside=np.abs(np.arange(len(scores))-peak)>round(.003*sr);margin=float(scores[peak]-max(scores[outside],default=-1.))
        rows.append({'eligible':bool(scores[peak]>=.90 and margin>=.02 and 2<peak<len(scores)-3),'output_frame':int(target+peak-search),'template_correlation':float(scores[peak]),'alternative_peak_margin':margin})
    return rows

def _smooth(x):
    x=np.clip(x,0,1);return x*x*(3-2*x)

def wet_percussion_loop(source,*,source_origin_frame,source_frames,known_beats,target_frames,sample_rate,
                        audible_gain=.22,pre_context_seconds=.020):
    """Return actual repeating high-band layer and its own measured clock audit.

    `source_frames` is 17 consecutive native source beat coordinates. Known
    beats identify real source observations, and never include inferred ones.
    `target_frames` is the full 32-beat output clock, exactly in samples.
    Source and rendered-reference waveform must be unique and recognized; the
    original pair/combined energy, voice, rhythm gates still follow separately.
    """
    sr=sample_rate;source=np.asarray(source,dtype=np.float32);sx=np.asarray(source_frames,dtype=np.int64);tx=np.asarray(target_frames,dtype=np.int64)
    if source.ndim!=2 or source.shape[1]!=2 or len(sx)!=17 or len(tx)!=33 or tx[0]!=0 or np.any(np.diff(sx)<=0)or np.any(np.diff(tx)<=0)or not np.isfinite(source).all():raise ValueError('Incomplete physical loop/target clock')
    if not 0<audible_gain<=.35:raise ValueError('Wet loop gain exceeds reviewed small effect bound')
    native_period=float(np.median(np.diff(sx)))/sr;ctx=round(2*native_period*sr);lo=int(sx[0]-source_origin_frame);hi=int(sx[-1]-source_origin_frame)
    if lo<ctx or hi>len(source):raise ValueError('Required native loop preroll missing')
    seam,reason=assess_join(source[hi-ctx:hi],source[lo-ctx:lo],sr,native_period)
    if seam is None:raise ValueError('Original native loop seam refused: '+reason)
    # Only the upper percussive layer repeats; never double the dry bass.
    s=sosfiltfilt(butter(3,[1800,6200],'bandpass',fs=sr,output='sos'),source,axis=0).astype(np.float32)
    n=int(tx[-1]);layer=np.zeros((n,2),np.float32);lead=round(pre_context_seconds*sr);fade=round(.004*sr);max_adjust=round(.025*sr);adjustments=[]
    for repetition in range(2):
        for j in range(16):
            a=int(sx[j]-source_origin_frame-lead);b=int(sx[j+1]-source_origin_frame-lead);d0=int(tx[16*repetition+j]-lead);d1=int(tx[16*repetition+j+1]-lead);size=d1-d0
            if a<0 or b>len(s)or abs((b-a)-size)>max_adjust:raise ValueError('Native percussion repeat would require excessive between-attack adjustment')
            block=np.zeros((size,2),np.float32);good=min(size,b-a);block[:good]=s[a:a+good];f=min(fade,good//4)
            block[:f]*=_smooth(np.arange(f)/max(1,f-1))[:,None].astype(np.float32);block[good-f:good]*=(1-_smooth(np.arange(f)/max(1,f-1)))[:,None].astype(np.float32)
            left=max(0,d0);right=min(n,d1)
            if right>left:layer[left:right]=block[left-d0:right-d0]
            adjustments.append(dict(repetition=repetition,beat=j,length_delta_frames=size-(b-a),protected_attack_lead_frames=lead))
    p=np.linspace(0,1,n);envelope=audible_gain*_smooth(p/.13)*(1-_smooth((p-.88)/.12));layer*=envelope[:,None].astype(np.float32)
    # Independently locate the real high-band template in the *actual* wet
    # signal. It is not a copied metadata claim. No unknown beat counts.
    band=(1800,3200);sos=butter(3,band,'bandpass',fs=sr,output='sos');sb=sosfiltfilt(sos,s.mean(axis=1).astype(np.float64));wb=sosfiltfilt(sos,layer.mean(axis=1).astype(np.float64));templates=[];native_centres=[];indices=[];pre=round(.012*sr);post=round(.030*sr)
    for j in range(1,16):
        if j not in known_beats:continue
        at=int(sx[j])-source_origin_frame
        # Short initial high transient, same pre-context as stock matcher.
        if at<pre or at+post>len(sb):continue
        templates.append(sb[at-pre:at+post]);native_centres.append(at);indices.append(j)
    if not templates:raise ValueError('No physical wet percussion reference')
    templates=np.asarray(templates,dtype=np.float64);original=_native_template_rows(sb,native_centres,templates,sr);eligible=[i for i,r in enumerate(original)if r['eligible'] and abs(r['output_frame']-native_centres[i])<=.003*sr]
    if len(eligible)<8:raise ValueError('Wet loop source has fewer than eight independently observable high-band events')
    audits=[]
    for repetition in range(2):
        selected=[i for i in eligible if envelope[int(tx[repetition*16+indices[i]])]>=.05];centres=[int(tx[repetition*16+indices[i]]) for i in selected]
        rows=_native_template_rows(wb,centres,templates[selected],sr);measured=[dict(beat=indices[i],target_frame=t,delay_seconds=(r['output_frame']-t)/sr,correlation=r['template_correlation'])for i,t,r in zip(selected,centres,rows)if r['eligible']];maxerr=max((abs(r['delay_seconds'])for r in measured),default=None)
        if len(measured)<min(8,len(selected)) or not measured or maxerr>.003:raise ValueError('Actual repeated wet percussion fails original 3 ms / coverage requirement: '+str((len(measured),len(selected),maxerr)))
        audits.append(dict(repetition=repetition,recognized=len(measured),source_observable_audible=len(selected),maximum_error_seconds=maxerr,measured=measured))
    return layer,dict(native_join=seam,wet_clock_audits=audits,adjustments=adjustments,exact_target_frames=tx.tolist(),wet_source_observable_beats=len(eligible),native_dry_unchanged=True,method='explicit upper-percussion repeat with between-attack micro joins; no resampling; actual wet template and downstream stock gates')
