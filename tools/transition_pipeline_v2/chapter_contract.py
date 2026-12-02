"""Respect only the original approved automatic chapter exceptions.

No new exception, no shorter-than-approved exception, no relaxed acoustic
check. The original whole-program and actual CUE audits still run.
"""

def approved_floors(plan,rows):
    from superdj.playtime_policy import audit_playtime
    report=audit_playtime(plan,rows)
    if not report['passed'] or report['normal_count']<report['minimum_normal_count']:
        raise RuntimeError('Automatic set has no approved chapter contract')
    floors={}
    for item in report['exceptions']:
        identity=item['id'];section=plan['sections'][identity];seconds=float(section['predicted_chapter_seconds'])
        if not 60<=seconds<179.95 or section.get('locked_start')or section.get('locked_end'):continue
        reason=section.get('chapter_duration_exception_reason')
        if not section.get('duration_exception')or not reason or reason!=item['reason']:continue
        floors[identity]=seconds
    return floors

def floor(search,identity):return getattr(search,'chapter_floors',{}).get(identity,180.)-.05

def native_cues(analyzer,identity,role,section,*,fixed,reference):
    """Complete supported bar candidates, not arbitrary fractional trims."""
    if fixed:return [reference]
    record=analyzer.records[identity];grid=analyzer.inspect(record,.75);points=[]
    for cue in map(float,grid.bars):
        if not 0<=cue<=record['duration']:continue
        if role=='tail'and cue<section['start']+60:continue
        if role=='head'and cue>section['end']-60:continue
        if analyzer._window(record,role,1,cue)['state']=='fits':points.append(cue)
    return list(dict.fromkeys([reference]+sorted(points,key=lambda c:abs(c-reference))))
