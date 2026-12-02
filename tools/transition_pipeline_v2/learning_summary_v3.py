"""Compact, censored learning rows from exact final ordered ladder states.

No preliminary denial is turned into an acoustic target. The detailed proof
belongs to the deduplicated ladder store; this report retains its exact digest
and context so future learning can join it without duplicating large artifacts.
Only actually verified final mixed PCM or an explicitly measured combined-front
failure is labelled. Unconfirmed mix-stage exceptions retain null labels.
"""
from __future__ import annotations

from collections import Counter,defaultdict
from pathlib import Path
import hashlib
import json


def digest(value):return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def rd(path):return json.loads(Path(path).read_text('utf8'))


def catalogue(root, *, legacy_catalogue=None, extension_manifest=None):
    root=Path(root);path=root/'V3_LADDER_CATALOGUE.json'
    if path.is_file():
        doc=rd(path);nodes=doc['variants'];assert digest(nodes)==doc['sha256'];return nodes
    # Older programmes need caller-supplied original catalogue and extension
    # witnesses. Never infer task locations or guess the old rank order.
    if legacy_catalogue is None or extension_manifest is None:
        raise ValueError('Require a bound V3 catalogue or explicit legacy catalogue and extension manifest')
    try:from .continuation_effects import extended
    except ImportError:from continuation_effects import extended
    desc=rd(extension_manifest);old=[dict(n,rank=i+1)for i,n in enumerate(n for n in rd(legacy_catalogue)['variants']if n['automatic_allowed'])]
    if digest(old)!=desc['old_catalogue_sha256']:raise ValueError('Historical method catalogue changed')
    nodes=extended(old)
    if digest(nodes)!=desc['new_catalogue_sha256']:raise ValueError('Historical extension catalogue changed')
    return nodes


def labels(step):
    disposition=step['disposition'];checks=step.get('checks')or{};evidence=step.get('evidence')or checks.get('evidence')or{}
    if disposition=='precheck_skipped' and evidence.get('reason')=='Invalid current switch authority in geometry cache request':return 'service_metadata_invalid',None
    if disposition=='switch_used':return 'terminal_choice',None
    if disposition in ('passed','native_effect_passed') and step.get('actual_mix_started')is True and checks.get('passed')is True and isinstance(checks.get('pcm_sha256'),str)and len(checks['pcm_sha256'])==64:
        return 'actual_verified_mixed_pcm',True
    if disposition=='mix_refused':
        if evidence.get('stage')=='actual combined individual percussion front' and step.get('actual_mix_started')is True and checks.get('passed')is False:
            return 'actual_measured_combined_front_refusal',False
        if evidence.get('stage')=='exact_post_routing_preblend_coverage' or evidence.get('full_audio_produced')is False:
            return 'postroute_preblend_refusal',None
        return 'mix_stage_refusal_waveform_unconfirmed',None
    return disposition,None


def summarize(root,*,include_rows=True,read_state=None,legacy_catalogue=None,extension_manifest=None):
    root=Path(root).resolve(strict=True);result=rd(root/'RESULT.json')
    if result.get('ready')is not True:raise ValueError('Require a completed measured programme')
    if read_state is None:
        try:from .verdict_journal_v3 import read_state
        except ImportError:from verdict_journal_v3 import read_state
    nodes=catalogue(root,legacy_catalogue=legacy_catalogue,extension_manifest=extension_manifest);catalogue_hash=digest(nodes);by={int(n['rank']):n for n in nodes};order=result['original_source_order']
    counts=Counter();statistics=Counter();check_counts=Counter();independent=defaultdict(set);rows=[];total=0;bad=0;scoped=[]
    for pair in zip(order,order[1:]):
        b=read_state(root/'ladders'/('_'.join(pair)+'.json'))
        if b['binding']['catalogue_sha256']!=catalogue_hash or tuple(b['binding']['pair'])!=pair or b.get('accepted')is None:
            raise ValueError('Final book/catalogue or accepted state changed')
        scoped.append(dict(pair=list(pair),state_sha256=digest(b),steps=len(b['steps'])))
        for rank,step in sorted(b['steps'].items(),key=lambda z:int(z[0])):
            node=by[int(rank)];key=node['variant_id']
            if step.get('variant_id',key)!=key:raise ValueError('Ladder rank refers to another method')
            pre=step.get('precheck')or{};disposition,label=labels(step);total+=1;counts[disposition]+=1
            prediction=pre.get('verdict','proof_or_unknown');statistics[(node['method'],prediction,disposition,str(label))]+=1
            for name,value in (pre.get('check_results')or{}).items():
                state=value.get('state','unknown')if isinstance(value,dict)else str(value);k=node['method'],str(name),str(state),str(label);check_counts[k]+=1;independent[k].add(pair)
            if prediction in ('REJECT','reject','failed')and label is True:bad+=1
            if include_rows:rows.append(dict(pair=list(pair),rank=int(rank),method=node['method'],bars=node.get('bars'),variant_id=key,context_sha256=step.get('candidate_sha256'),proof_sha256=digest(step),forecast=prediction,disposition=disposition,actual_mixed_pcm_label=label,seconds=step.get('seconds'),censored=label is None))
    return dict(schema='superdj-learning-v3',catalogue_sha256=catalogue_hash,pairs=len(scoped),steps=total,labels=dict(counts),observed_false_rejects_among_actual_labels=bad,
        actual_labels=sum(n for k,n in counts.items()if k in ('actual_verified_mixed_pcm','actual_measured_combined_front_refusal')),censored_rows=total-sum(n for k,n in counts.items()if k in ('actual_verified_mixed_pcm','actual_measured_combined_front_refusal')),
        forecast_disposition=[dict(method=k[0],forecast=k[1],outcome=k[2],label=k[3],count=n)for k,n in sorted(statistics.items())],
        per_check=[dict(method=k[0],check=k[1],state=k[2],label=k[3],count=n,distinct_pairs=len(independent[k]))for k,n in sorted(check_counts.items())],
        books=scoped,rows=rows if include_rows else None,notes='Censored proof/administrative/source labels are NOT evidence of acoustic inability; no population false-refusal rate inferred.')


if __name__=='__main__':
    import sys
    root=Path(sys.argv[1]);sys.path.insert(0,str(root))
    report=summarize(root,include_rows=False);print(json.dumps({k:report[k]for k in ('schema','pairs','steps','labels','actual_labels','censored_rows','observed_false_rejects_among_actual_labels')},ensure_ascii=False,indent=2))
