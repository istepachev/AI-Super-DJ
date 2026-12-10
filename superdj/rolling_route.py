"""Replan automatic folder mixes around acoustically refused source joins."""
from copy import copy
from pathlib import Path

from .compact import CompactRouteRefusal
from .storage import write_json
from .transition_quality import TransitionFailure


def render_unused_folder(args, records, *, planner, renderer):
    remaining = list(records)
    rejected_pairs = set()
    diagnostics = []
    root = Path(args.work).resolve(strict=True)
    for position in range(1, 2*len(records)+2):
        trial = copy(args)
        trial.work = str(root/f'route-{position:03}')
        Path(trial.work).mkdir(exist_ok=True)
        try:
            selected = planner(trial, remaining, route={'forbidden_edges': sorted(rejected_pairs)})
            return renderer(trial, remaining, selected)
        except CompactRouteRefusal as error:
            blocked = set(error.unsupported_auto_sources)
            if blocked:
                supported = [row for row in remaining if row['id'] not in blocked]
                if len(supported) == len(remaining) or len(supported) < 3:
                    raise
                remaining = supported
                rejected_pairs = {pair for pair in rejected_pairs if not blocked.intersection(pair)}
                diagnostics.append({'removed_sources': sorted(blocked), 'reason': str(error)})
                message = f'Excluded {len(blocked)} tracks without a supported automatic SYNC window'
            elif error.pair and tuple(error.pair) not in rejected_pairs:
                rejected_pairs.add(tuple(error.pair))
                diagnostics.append({'refused_edge': error.pair, 'reason': str(error)})
                message = f'Replanning the unavailable edge {error.pair}'
            else:
                raise
        except TransitionFailure as error:
            pair = error.outgoing, error.incoming
            if pair in rejected_pairs:
                raise
            rejected_pairs.add(pair)
            diagnostics.append({'refused_edge': pair, 'reason': str(error)})
            message = f'Replanning the audited edge {pair}'
        write_json(root/'rolling_route_recovery.json', diagnostics)
        print(message, flush=True)
    raise RuntimeError('Automatic rolling route search exhausted its finite edge alternatives')
