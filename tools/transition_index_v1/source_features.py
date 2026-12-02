"""Compact local feature queries and retained native observation extraction."""
from bisect import bisect_left
from math import isfinite,sqrt
from local_index import Attack,digest,source_sha

class PrefixSeries:
    def __init__(self,rows,field):
        points=sorted((float(r['time']),float(r[field]))for r in rows if isinstance(r.get('time'),(int,float))and isinstance(r.get(field),(int,float))and isfinite(r['time'])and isfinite(r[field]))
        self.times=tuple(t for t,_ in points);prefix=[0.]
        for _,v in points:prefix.append(prefix[-1]+v)
        self.prefix=tuple(prefix)
    def mean(self,first,last):
        i=bisect_left(self.times,first);j=bisect_left(self.times,last)
        return (self.prefix[j]-self.prefix[i])/(j-i)if j>i else None

class LocalFeatures:
    """Independent signal-feature binding, separate from timing/CUE key."""
    def __init__(self,record,bass_profile=None,local_chroma=None):
        structure=record.get('structure',[]);voice=record.get('vocal_stem',{}).get('profile',[]);profile=bass_profile or {};chroma=local_chroma or []
        self.binding=digest([source_sha(record),structure,voice,profile,chroma,'local-proxies-v1'])
        self.energy=PrefixSeries(structure,'energy');self.tonal=PrefixSeries(structure,'tonal_activity_proxy');self.voice=PrefixSeries(voice,'foreground_risk')
        bass=profile.get('rows',[])if profile.get('executed')is True and profile.get('source_sha256')==source_sha(record) and isinstance(profile.get('reference_dbfs'),(int,float)) and profile['reference_dbfs']>=-60 else []
        self.bass=PrefixSeries(bass,'bass_dbfs');self.bass_rows=tuple(sorted((r['time'],r['end'],r['bass_dbfs'])for r in bass if all(isinstance(r.get(k),(int,float))and isfinite(r[k])for k in ('time','end','bass_dbfs'))and r['time']<r['end']))
        self.bass_starts=tuple(r[0]for r in self.bass_rows);self.threshold=profile.get('threshold_dbfs')if self.bass_rows else None
        self.chroma=tuple(PrefixSeries([{'time':r['time'],'value':r['chroma'][k]}for r in chroma if isinstance(r.get('chroma'),(list,tuple))and len(r['chroma'])==12],'value')for k in range(12))
    def window(self,first,last):
        if not isfinite(first)or not isfinite(last)or first>=last:raise ValueError('Invalid local measurement window')
        chroma=[p.mean(first,last)for p in self.chroma];coverage=supported=longest=run=0.;previous=None
        if isinstance(self.threshold,(float,int)) and isfinite(self.threshold):
            i=max(0,bisect_left(self.bass_starts,first)-1);j=bisect_left(self.bass_starts,last)
            for a,b,power in self.bass_rows[i:j]:
                a=max(a,first);b=min(b,last)
                if b<=a:continue
                # Overlap or gaps are not evidence of continuous coverage.
                if previous is not None and abs(a-previous)>1e-6:run=0.
                if previous is not None and a<previous:coverage=-1;break
                previous=b;coverage+=b-a
                if power>=self.threshold:supported+=b-a;run=0.
                else:run+=b-a;longest=max(longest,run)
        full=.98*(last-first)<=coverage<=1.000001*(last-first)
        return dict(state='UNKNOWN',binding=self.binding,energy=self.energy.mean(first,last),tonal_activity=self.tonal.mean(first,last),vocal_risk=self.voice.mean(first,last),bass_dbfs=self.bass.mean(first,last),bass_support_fraction=supported/coverage if full else None,longest_weak_bass_seconds=longest if full else None,local_chroma=chroma if all(v is not None for v in chroma)else None,hard_reject=False)

def pair_advice(a,b,*,semitones=0):
    v=[a.get('vocal_risk'),b.get('vocal_risk')];low=[a.get('bass_support_fraction'),b.get('bass_support_fraction')]
    chroma_a=a.get('local_chroma');chroma_b=b.get('local_chroma');correlation=None
    if chroma_a and chroma_b:
        shifted=[chroma_b[(i-semitones)%12]for i in range(12)];norm=sqrt(sum(x*x for x in chroma_a)*sum(x*x for x in shifted))
        if norm:correlation=sum(x*y for x,y in zip(chroma_a,shifted))/norm
    return dict(state='UNKNOWN',hard_reject=False,simultaneous_voice_risk=all(x>.35 for x in v)if all(x is not None for x in v)else None,
                bass_support=low,local_chroma_cosine=correlation,energy_difference=abs(a['energy']-b['energy'])if a.get('energy')is not None and b.get('energy')is not None else None,
                scope='source-only heuristic risks; active gain/phase/actual waveform and final quality remain required')

def retained_observations(source,rate,receipt_id,role):
    """Exact numeric native observations saved by the original extractor.

    The native mixture template reference delay is measured relative to the
    saved event source time (see superdj.attack_references). Native-ambiguous
    candidates are explicitly marked and never become timing controls.
    """
    events=[];by_beat={}
    def add(row,kind,*,time=None,nominal=None,confidence=None,strength=None,level=None):
        t=row.get('source_seconds')if time is None else time
        if not isinstance(t,(float,int))or not isfinite(t):return
        n=row.get('nominal_source_seconds')if nominal is None else nominal
        events.append(Attack(round(t*rate),round(n*rate)if isinstance(n,(float,int))and isfinite(n)else None,kind,confidence,None,digest([receipt_id,role,kind,row]),strength,level))
    for row in source.get('events',[]):
        if 'source_seconds'not in row:continue
        by_beat[row['beat']]=row
        add(row,'observed_primary_family',confidence=row.get('source_template_correlation'),strength=row.get('strength'),level=row.get('low_power'))
    for row in source.get('native_rhythm_observations',[]):
        add(row,'observed_native_figure_unassigned_to_grid',strength=row.get('strength'),level=row.get('low_power'))
    for row in source.get('unverified_native_bass_candidates',[]):
        add(row,'ambiguous_bass_candidate',confidence=row.get('source_template_correlation'))
    for row in source.get('low_frequency_gap_recovery',{}).get('native_source_observability',{}).get('checks',[]):
        for key in ('native_mixture_reference','native_estimated_percussion_reference'):
            ref=row.get(key,{})
            if ref.get('recognized')is True and isinstance(ref.get('delay_seconds'),(float,int)) and isinstance(row.get('source_seconds'),(float,int)):
                add(row,'recovered_bass_'+key,time=row['source_seconds']+ref['delay_seconds'],nominal=row['source_seconds'],confidence=ref.get('correlation'))
    for view,rows in source.get('native_mixture_reference',{}).get('visibility',{}).items():
        for row in rows:
            parent=by_beat.get(row.get('beat'));delay=row.get('native_reference_delay_seconds')
            if parent and row.get('recognized_in_native_mixture')is True and isinstance(delay,(float,int)):
                add(row,'observed_mixture_'+view,time=parent['source_seconds']+delay,nominal=parent['source_seconds'],confidence=row.get('template_correlation'))
    return events
