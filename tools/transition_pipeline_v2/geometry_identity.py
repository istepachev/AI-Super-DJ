"""Arithmetic geometry excludes authorization text only after fresh validation."""
from copy import deepcopy

def normalize(plan,normalized):
 from renderer_factory import cut_authority
 for edge,target in zip(plan['edges'],normalized['edges']):
  if edge.get('transition_policy')=='native_switch':
   if not edge.get('finite_terminal_switch')or edge.get('native_switch_authority_sha256')!=cut_authority(edge['from'],edge['to'],edge):raise __import__('superdj_rebuild.errors',fromlist=['ServiceBlocked']).ServiceBlocked('Invalid current switch metadata in geometry cache request; no musical refusal',producer_started=False)
  for key in ('native_switch_authority_sha256','finite_terminal_journal_sha256'):target.pop(key,None)
 return normalized

def rebind(geometry,plan):
 edges={(e['from'],e['to']):e for e in plan['edges']};result=dict(geometry);result['transitions']=deepcopy(geometry['transitions'])
 for transition in result['transitions']:
  if 'native_switch_authority_sha256'in transition:transition['native_switch_authority_sha256']=edges[(transition['from'],transition['to'])]['native_switch_authority_sha256']
 return result
