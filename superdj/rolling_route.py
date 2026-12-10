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
    progress_path = root/'rolling_route_recovery.json'
    previous = [int(path.name.removeprefix('route-')) for path in root.glob('route-*')
                if path.name.removeprefix('route-').isdigit()]
    start = max(previous, default=0)+1
    for position in range(start, start+2*len(records)+1):
        trial = copy(args)
        trial.work = str(root/f'route-{position:03}')
        Path(trial.work).mkdir(exist_ok=True)
        try:
            selected = planner(trial, remaining, route={'forbidden_edges': sorted(rejected_pairs)})
            ordered = selected['order']
            sections = selected.get('sections', {})
            short = next((i for i, key in enumerate(ordered)
                          if sections.get(key, {}).get('predicted_chapter_seconds', 60) < 60-1e-6), None)
            if short is None:
                return renderer(trial, remaining, selected)
            # The outgoing handoff determines the next CUE boundary. At the
            # end of the set, choose another incoming handoff for that source.
            side = min(short, len(ordered)-2)
            pair = tuple(ordered[side:side+2])
            if pair in rejected_pairs:
                raise ValueError('The planner reused an unavailable short chapter edge')
            rejected_pairs.add(pair)
            diagnostics.append({'refused_edge': pair, 'reason': 'CUE chapter below one minute'})
            message = f'Replanning the short chapter at {pair}'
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
        write_json(progress_path, diagnostics)
        print(message, flush=True)
    raise RuntimeError('Automatic rolling route search exhausted its finite edge alternatives')
