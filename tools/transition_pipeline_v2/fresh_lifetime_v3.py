"""Fresh-programme-only bindings for the already reviewed V3 lifetime paths.

No historical prepared audio or order is copied. The cold plan is created
only after the current adoption and Mood order have been verified. Cold
archival stays lazy: the existing five-source lifecycle retires a verified
source at its own boundary and the original archive/restore checks stay in
force. A full initial compaction is used only when requested by the existing
own-work admission, never to expand a configured limit.
"""
from __future__ import annotations

import json
from pathlib import Path
import hashlib
import os

_LIMIT_GB=64
_policy_original=None


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_text('utf8'))


def bounded_runtime(runtime):
    """Use the stricter documented aggregate limit, without editing settings.

    Both the independent admission and SDK scratch checks inspect the same
    selected root. Do not widen limits even if a different local config had
    previously been raised. This adapter does no inventory and runs only in
    the new owned child before an audio producer.
    """
    from superdj import storage_budget
    global _policy_original
    def narrow(value):
        value=dict(value)
        maximum=value.get('storage_max_gb')
        if not isinstance(maximum,(int,float)) or isinstance(maximum,bool) or maximum<=0:
            raise RuntimeError('Invalid configured aggregate bound')
        value['storage_max_gb']=min(maximum,_LIMIT_GB)
        return value
    if _policy_original is None:
        original=storage_budget.workstation_policy;_policy_original=original
        def guarded():return narrow(original())
        storage_budget.workstation_policy=guarded
    return narrow(runtime)


def cold_plan(root,order):
    """Bind only the exact current preparation/adoption and locked order."""
    root=Path(root).resolve(strict=True);order=list(order)
    files={};prep=read(root/'PREPARATION_COMPLETE.json');adoption=read(root/'input_adoption.json');adopted=read(root/'adopted_prepared.json');req=read(root/'BUILD_REQUEST.json')
    if prep.get('ready') is not True or adoption.get('state')!='completed' or req.get('order_locked_after_standard_mood_planning') is not True or req['source_order']!=order or set(adopted)!=set(order) or len(order)!=len(set(order)):
        raise RuntimeError('Fresh cold lifetime requires the exact admitted current preparation and locked Mood order')
    canonical=Path(adoption['canonical_work']).resolve()
    if not canonical.is_relative_to(root/'working'):raise RuntimeError('Current adopted source workspace escaped owned task')
    for row in prep['outputs']:
        original=Path(row['path']);relative=original.relative_to(root/'source_preparation');p=canonical/'source_preparation'/relative
        if str(p)!=adopted[row['id']][row['role']] or not p.is_relative_to(canonical) or len(row['sha256'])!=64:
            raise RuntimeError('Current adopted source differs from the original exact witness')
        if str(p) in files:raise RuntimeError('Two original prepared roles alias the same path')
        files[str(p)]=dict(source_id=row['id'],role=row['role'],sha256=row['sha256'])
    if {r['source_id'] for r in files.values()}!=set(order):raise RuntimeError('Incomplete original preparation mapping')
    return dict(schema='immutable_prepared_cold_storage.v1',order=order,initial_keep_ids=order[:5],max_hot_sources=5,files=files,
                preparation_sha256=sha(root/'PREPARATION_COMPLETE.json'),adoption_sha256=sha(root/'input_adoption.json'),adopted_prepared_sha256=sha(root/'adopted_prepared.json'))


def activate_existing(media):
    # The unmodified original module loads/validates its own exact contract.
    import cold_baseline_inputs as cold
    value=cold.load()
    if value is None:return False
    cold._media=media;cold._hot.clear()
    for identity in value['initial_keep_ids']:cold._hot[identity]=None
    cold.log('v3_lazy_source_lifetime_active',max_hot_sources=value['max_hot_sources'],new_music_attempts=0)
    return True


def begin_after_plan(root,order,media,lease):
    root=Path(root).resolve(strict=True);path=root/'COLD_BASELINE_PLAN.json'
    lease.verify();lease.dispatch.assert_children_finished()
    if not path.exists():
        value=cold_plan(root,order)
        # Metadata only; a write-admission before the marker is made durable.
        size=len(json.dumps(value,ensure_ascii=False).encode('utf8'))
        media.admission('v3_fresh_cold_plan_metadata',dict(maximum_new_bytes=size+65536,peak_ram_bytes=16*1024**2,finishing_bytes=0))
        temp=path.with_suffix('.new')
        with temp.open('x',encoding='utf8')as f:
            json.dump(value,f,ensure_ascii=False,indent=2);f.flush();os.fsync(f.fileno())
        os.replace(temp,path)
    if not activate_existing(media):raise RuntimeError('Fresh cold lifecycle was not installed')
    import task_storage,cold_baseline_inputs as cold
    from superdj_rebuild.errors import ServiceBlocked
    try:task_storage.check(700_000_000)
    except ServiceBlocked as error:
        if 'explicit own-work bound' not in str(error):raise
        cold.install_and_compact(media)
