"""Read-only attribution of a retained programme's attempts and failure stages.

Cumulative snapshots are never added together. Parent timers overlap child
timers; elapsed attempt time includes checks/control as well as DSP.
"""
from pathlib import Path
import argparse
import json
import re
from datetime import datetime,timezone


def _read(path):
    if path.stat().st_size>16*1024**2:
        raise ValueError('Performance metadata exceeds the bounded reader limit')
    return json.loads(path.read_text(encoding='utf-8-sig'))


def failure_kind(failure):
    evidence=failure.get('evidence') or {}
    text=failure.get('error','').lower()
    if evidence.get('stage')=='source-only timing preflight':return 'native_source_map'
    if evidence.get('final_attack') or 'stretched attack' in text:return 'rendered_deck'
    if 'coverage' in text:return 'recognition_coverage'
    if 'rendered attacks differ' in text:return 'paired_decks'
    if failure.get('type')=='RenderSearchBudgetExceeded':return 'search_budget'
    if failure.get('type')=='TransitionFailure':return 'actual_transition'
    return 'other'


def control_gaps(directory,first_revision,last_revision):
    """Artifact-timestamp evidence, separate from active-attempt/DSP timers."""
    gaps=[]
    paths=list(directory.parent.glob('party_request_*.json'))
    if len(paths)>10000:raise ValueError('Too many continuation requests')
    for path in paths:
        match=re.fullmatch(r'party_request_(\d{8}T\d{6})_\d+\.json',path.name)
        if not match:continue
        recipe=_read(path).get('recipes',{}).get('party',{})
        revision=recipe.get('revision')
        if type(revision)is not int or not first_revision<revision<=last_revision:continue
        previous=directory/f'session_performance_{revision-1}.json'
        if not previous.is_file():continue
        accepted=datetime.strptime(match[1],'%Y%m%dT%H%M%S').replace(tzinfo=timezone.utc).timestamp()
        gaps.append({'next_revision':revision,'seconds':max(0.,accepted-previous.stat().st_mtime)})
    return {'intervals':len(gaps),'seconds':sum(row['seconds'] for row in gaps),
        'basis':'Previous performance-file mtime to next archived request acceptance timestamp; requires original unmodified artifact timestamps.',
        'not_dsp_time':True}


def audit(directory, *, first_revision=None):
    directory=Path(directory)
    reports=[]
    # Only direct known metadata files, never recurse through audio/scratch.
    for path in directory.glob('session_performance_*.json'):
        match=re.fullmatch(r'session_performance_(\d+)\.json',path.name)
        if match and (first_revision is None or int(match[1])>=first_revision):
            reports.append((int(match[1]),path))
    reports.sort()
    if not reports:raise ValueError('No per-attempt performance snapshots found')
    if len(reports)>10000:raise ValueError('Too many performance snapshots')
    attempts=[]
    latest=None
    for revision,path in reports:
        data=_read(path)
        latest=data
        attempts.append({'revision':revision,'elapsed_seconds':data.get('elapsed_seconds',0.)})
    metrics=latest.get('cumulative_metrics',{})
    failures={}
    for revision,_ in reports:
        path=directory/f'attempt{revision}_failure.json'
        if path.is_file():
            kind=failure_kind(_read(path));failures[kind]=failures.get(kind,0)+1
    prediction=directory/'prediction.json'
    duration=_read(prediction).get('duration_seconds') if prediction.is_file() else None
    elapsed=sum(a['elapsed_seconds'] for a in attempts)
    return {
        'first_revision':reports[0][0],'last_revision':reports[-1][0],
        'recorded_attempts':len(attempts),'attempt_elapsed_seconds':elapsed,
        'planned_audio_seconds':duration,
        'recorded_attempt_time_to_audio_ratio':elapsed/duration if duration else None,
        'latest_cumulative_seconds':metrics.get('seconds',{}),
        'latest_counts':metrics.get('counts',{}),
        'latest_render_index':latest.get('render_index',metrics.get('render_index',{})),
        'between_attempt_control_gaps':control_gaps(directory,reports[0][0],reports[-1][0]),
        'failure_categories':failures,
        'verified_delivery_present':(directory/'final_receipt.json').is_file(),
        'interpretation':[
            'Attempt elapsed values are separate observed intervals; revision numbers are not full-render counts.',
            'Latest cumulative timers include earlier work; do not add them to attempt elapsed or sum snapshots.',
            'Parent wall timers overlap their children; stage seconds are not additive.',
            'Time outside recorded attempts is not attributed by these files.',
            'A missing receipt does not prove that no output exists; inspect delivery before resuming.'
        ]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--first-revision',type=int)
    args=parser.parse_args()
    print(json.dumps(audit(args.directory,first_revision=args.first_revision),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
