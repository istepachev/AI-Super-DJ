"""Re-find measured transients inside decoded stereo review files."""
import numpy as np
from .source_deck_fronts import _match


def search_attack(source, frame, decoded, target, rate):
    """Use two widths, both channels and unknown lag within +/- 50 ms.

    A trim at the beginning of an incoming track has no preceding samples.
    Never pad that trim or use bytes before it as evidence.
    """
    span = round(.050*rate)
    pre = min(round(.006*rate),target,frame)
    findings = []
    for sec in (.011,.017):
        length = round(sec*rate)
        if frame-pre<0 or frame+length>len(source) or target+length>len(decoded):
            raise ValueError("Incomplete attack window")
        start = max(0,target-pre-span)
        end = min(len(decoded),target+length+span)
        x = source[frame-pre:frame+length].astype(np.float64)
        y = decoded[start:end].astype(np.float64)
        # Keep the leading edge even when low frequencies dominate the RMS.
        change = np.diff(x,axis=0)
        if np.mean(change**2)<1.e-16:
            return None
        # Give the derivative the same RMS weight as the original. A
        # sustained low note can otherwise match the next cycle as well.
        gain = np.sqrt(np.mean(x**2)/np.mean(change**2))
        score_x = np.column_stack((x[1:], change*gain))
        score_y = np.column_stack((y[1:], np.diff(y,axis=0)*gain))
        lag,best,other = _match(score_y,score_x,round(.001*rate))
        if best<.94 or best-other<.025:
            return None
        findings.append((start+lag+pre,best,best-other))
    if findings[0][0]!=findings[1][0]:
        return None
    return dict(frame=int(findings[0][0]),correlation=min(t[1] for t in findings),
                margin=min(t[2] for t in findings))


def separated_witness(original, rendered, frame, target, rate):
    """Compare independently separated percussion estimates, not the mix PCM.

    Require a distinct peak for two window lengths. If the bass is cyclic,
    demand agreement in two isolated frequency bands as well as reliable
    wide-band timing. A silent, missing or contradictory match stays open.
    """
    from .review_witness import support

    reach = round(.046*rate)
    pre = round(.004*rate) if target else 0
    start = max(0,target-pre-reach)
    evidence = []
    for seconds in (.011,.017):
        n = round(seconds*rate)
        if frame < pre or frame+n > len(original) or target+n>len(rendered):
            return None
        a = original[frame-pre:frame+n].astype(np.float64)
        b = rendered[start:target+reach+n].astype(np.float64)
        if not np.any(a) or not np.any(b):
            return None
        pos, corr, other = _match(np.diff(b,axis=0),np.diff(a,axis=0),round(.001*rate))
        evidence.append((int(start+pre+pos-target),float(corr),float(corr-other)))
    if (max(abs(u[0]) for u in evidence) > .00025*rate or
            abs(evidence[0][0]-evidence[1][0]) > round(rate*.0001)):
        return None
    corr = min(u[1] for u in evidence)
    margin = min(u[2] for u in evidence)
    if corr >= .65 and margin >= .10:
        return dict(method="stereo",windows=evidence)
    half = round(.050*rate)
    if (corr < .90 or min(frame,target)<half or
            frame+half>len(original) or target+half>len(rendered)):
        return None
    bands = support(rendered[target-half:target+half],
                    original[frame-half:frame+half],rate)
    if len(bands)<2 or any(abs(b["lag"]-evidence[0][0])>rate*.0001 for b in bands):
        return None
    return dict(method="band_consensus",windows=evidence,bands=bands)


def spectral_witness(original, rendered, frame, target, rate):
    """Test a masked event in two bands using the same stereo projection.

    Performs a new lag search in each of two passbands, for both durations.
    The input may start with an attack; omit the first millisecond at a hard
    boundary to avoid a spurious match due to a filter's initial conditions.
    A strong counterexample in another projection vetoes the result.
    """
    from .review_witness import _sos
    from scipy.signal import sosfiltfilt

    reach = round(.046*rate)
    pad = round(.100*rate)
    pre = min(frame, target, pad)
    if (min(frame, target)<0 or frame+pad>len(original)
            or target+pad>len(rendered) or rate<16000):
        return None
    # Same local geometry even if the source reference precedes a trim.
    begin = pre-round(.004*rate) if pre>=round(.004*rate) else pre+round(.001*rate)
    width = min(begin,reach)
    bands = ((1500,4000), (4000,min(8000,rate*.45)))
    def projections(data):
        return {"stereo": data, "mid": data.mean(axis=1,keepdims=True),
                "side": np.diff(data,axis=1)*.5, "L": data[:,:1], "R": data[:,1:]}
    usable = {}
    for low,high in bands:
        sos = _sos(rate,low,high)
        a,b = [projections(sosfiltfilt(sos,x[pos-pre:pos+pad],axis=0))
               for x,pos in ((original,frame),(rendered,target))]
        for view,ref in a.items():
            searches = []
            for seconds in (.011,.017):
                end = pre+round(rate*seconds)
                part = ref[begin:end]
                span = b[view][begin-width:end+reach]
                if min(np.mean(part**2),np.mean(span**2))<1.e-10:
                    break
                lag,score,other = _match(span,part,round(.001*rate))
                searches.append((int(lag-width),score,score-other))
            if len(searches)!=2:
                continue
            if min(w[1] for w in searches)<.65 or min(w[2] for w in searches)<.15:
                continue
            if abs(searches[0][0]-searches[1][0])>1:
                continue
            if max(abs(w[0]) for w in searches)>1:
                return None
            usable.setdefault(view,[]).append((low,high,searches))
    valid = [(view,result) for view,result in usable.items() if len(result)==2]
    if not valid:
        return None
    def rank(entry):
        return min(w[1] for _,_,rows in entry[1] for w in rows)
    view,result = max(valid,key=rank)
    windows = []
    for i in range(2):
        candidates=[p[i] for _,_,p in result]
        if abs(candidates[0][0]-candidates[1][0])>1:
            return None
        windows.append((max((p[0] for p in candidates),key=abs),
                        min(p[1] for p in candidates),min(p[2] for p in candidates)))
    return dict(method="spectral",view=view,bands=result,windows=windows)


def verify_percussion(original, rendered, frame, target, rate, event):
    """Retain broadband results. Use a separate test only with prior support."""
    witness = separated_witness(original,rendered,frame,target,rate)
    if witness is not None:
        return witness
    bands = {m["band"] for m in event.get("matches",())}
    from_contexts = (event.get("method")=="context_repeat" and len(bands)>=2
                     and len({p["start"] for p in event.get("proof",())})>=2)
    if (from_contexts or (target==0 and len(bands)>=2) or
            (event.get("method")=="band_repeat" and event.get("peers",0)>=2)):
        return spectral_witness(original,rendered,frame,target,rate)
    return None
