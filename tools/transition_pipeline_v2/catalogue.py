"""Load the exact ordered, source-independent V3 transition catalogue."""
import json
from pathlib import Path

try:
    from .continuation_effects import extended
    from .strict_ladder import digest
except ImportError:
    from continuation_effects import extended
    from strict_ladder import digest


def load(*, base=None, binding=None):
    here = Path(__file__).resolve().parent
    base = here/'catalogue_base.json' if base is None else Path(base)
    binding = here/'catalogue_binding.json' if binding is None else Path(binding)
    original = json.loads(base.read_text(encoding='utf-8-sig'))
    expected = json.loads(binding.read_text(encoding='utf-8-sig'))
    old = [dict(node, rank=i+1) for i, node in enumerate(n for n in original['variants'] if n['automatic_allowed'])]
    if digest(old) != expected['old_catalogue_sha256']:
        raise ValueError('Original catalogue identity changed')
    new = extended(old)
    if digest(new) != expected['new_catalogue_sha256']:
        raise ValueError('Extended catalogue identity changed')
    if len(new) != 246 or new[-1]['method'] != 'native_switch' or any(n['rank'] != i+1 for i,n in enumerate(new)):
        raise ValueError('Invalid ordered catalogue')
    return {'variants': new, 'sha256': expected['new_catalogue_sha256']}
