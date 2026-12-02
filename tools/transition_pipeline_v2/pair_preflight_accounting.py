"""Pair-dependent preflight is never a source-only cached failure."""
def record(search,error,*,seconds):
 from native_store import plain
 ev=error.evidence
 if ev.get('stage')!='prestretch_pair_ceiling'or ev.get('native_failure_cache_allowed')is not False:
  raise RuntimeError('Unknown preflight cannot advance the musical ladder')
 pair=(error.outgoing,error.incoming);book=search._book(pair)
 if book.state['accepted']is not None:
  # Existing accepted-prefix dependency ownership logic decides the successor.
  return
 search.start_actual(pair)
 book.finish('prerequisite_refused',dict(passed=False,evidence=plain(ev)),seconds=seconds,
             actual_mix_started=False,actual_source_started=False)
 search.note('exact_pair_ceiling_refused',pair=list(pair),rank=search.selected[pair]['rank'],
             evidence=plain(ev),seconds=seconds)
