"""Search for a safe subset of the two decks' original suggestions.

One control can affect its neighbours. Each observed attack lies between
its two adjacent control points, so a three-position window contains all
information needed to score a slot. Keep the best prefix per last two
choices. Never add, nudge, swap or average a proposed time.
"""
from __future__ import annotations

from fractions import Fraction
from itertools import product

from .attack_anchors import _ratio
from .onset_pair import compare_controls
from .onset_route import _integer


def _ok(before, after, rate, bounded):
    if abs(before)*4000 <= rate:
        return abs(after)*4000 <= rate
    if abs(before)*1000 <= 3*rate:
        return abs(after)*1000 <= 3*rate
    return not bounded or (abs(after)-abs(before))*4000 <= rate


def _window(x, y, i, offset, previous, current, following, rate):
    """Project one real onset exactly, using the previous interval if early."""
    if current:
        u, v, ok = _ratio(x, y, {i-1: x[i-1]+previous}, i, current)
        if not ok or min(u, v)*1000 <= rate*54:
            return False, None
    if offset is None or i == 0 and offset < 0:
        return True, None
    k = i if offset >= current else i-1
    a, b = (current, following) if k == i else (previous, current)
    width = x[k+1]+b-x[k]-a
    phase = y[k]-y[i]+Fraction((offset+x[i]-x[k]-a)*(y[k+1]-y[k]), width)
    if not y[0] <= round(phase+y[i]) < y[-1]:
        return False, None
    return True, phase


def _value(i, prev, now, nxt, baseline, clocks, y, rate, cells, bounded):
    actual = []
    for side in range(2):
        ok, phase = _window(clocks[side], y, i, cells[side][i][2],
                            prev[side], now[side], nxt[side], rate)
        if not ok:
            return
        actual.append(phase)
    a, b = actual
    common = cells[0][i][1] == cells[1][i][1] == "drums"
    actual.append(None if not common or a is None or b is None else b-a)
    exact = close = paired = 0
    for j, phase in enumerate(actual):
        orig = baseline[j][i]
        if (phase is None) != (orig is None):
            return
        if orig is not None:
            if not _ok(orig, phase, rate, bounded):
                return
            exact += abs(phase)*4000 <= rate
            close += abs(phase)*1000 <= rate*3
            paired += j == 2 and abs(phase)*4000 <= rate
    return exact, close, paired, sum(bool(v) for v in now)


def _path(cells, clocks, y, rate, before, veto, bounded):
    zero = (0, 0)
    active = {(zero, zero): (0, 0, 0, 0)}
    back = []
    for i in range(len(y)-1):
        choices = []
        for j, lane in enumerate(cells):
            d = lane[i+1][3] if i+1 < len(lane) and i+1 not in veto[j] else 0
            choices.append((d, 0) if d else (0,))
        state, pred = {}, {}
        for (prev, now), score in active.items():
            for nxt in product(*choices):
                v = _value(i, prev, now, nxt, before, clocks, y, rate, cells, bounded)
                if v is None:
                    continue
                new = tuple(a+b for a, b in zip(score, v, strict=True))
                key = (now, nxt)
                if key not in state or state[key] < new:
                    state[key], pred[key] = new, (prev, now)
        if not state:
            raise ValueError("No compatible original clock")
        active = state
        back.append(pred)
    end = max(active, key=active.get)
    retained = []
    for step in reversed(back):
        retained.append(end[0])
        end = step[end]
    return retained[::-1]


def shortlist(left, right, shared, rate, *, veto=((), ()), bounded=True):
    """Preserve both 250 us and 3 ms, on each deck and between decks.

    The default also limits further deterioration beyond 3 ms to 250 us.
    The thresholds-only comparison is a separate diagnostic. Use only
    the two original source plans. Re-evaluate the selected subset with
    a separate full-clock projector before reporting any improvements.
    """
    if type(bounded) is not bool:
        raise ValueError("Expected an explicit excursion guard")
    trial = compare_controls(left, right, shared, rate)
    size = trial["slots"]
    ticks = list(map(_integer, shared))
    y = [t-ticks[0] for t in ticks]
    rate = _integer(rate)
    cells = [plan[0] for plan in (left, right)]
    clocks, forbidden = [], []
    for lane, plan, excluded in zip(cells, (left, right), veto, strict=True):
        x = [_integer(w[0]) for w in lane]+[_integer(plan[1][-1])]
        clocks.append(x)
        blocked = set(map(_integer, excluded))
        if not blocked <= set(range(size)):
            raise ValueError("Veto outside the overlap")
        forbidden.append(blocked)
        for i, (_, _, phase, _) in enumerate(lane):
            step = x[i+1]-x[i]
            if (min(step, y[i+1]-y[i])*1000 <= rate*54 or
                    phase is not None and
                    2*abs(_integer(phase)) >= min(step, x[i]-x[i-1] if i else step)):
                raise ValueError("Event outside an unambiguous neighbourhood")
    original = [[None if w is None else Fraction(*w[0]) for w in trial["observations"][k]["phases"]]
                for k in ("a", "b", "b_minus_a")]
    retained = _path(cells, clocks, y, rate, original, forbidden, bounded)
    plans, removed = [], {}
    for j, side in enumerate(("a", "b")):
        revised, controls, omit = [], [], []
        for i, ((tick, kind, phase, d), chosen) in enumerate(zip(cells[j], retained, strict=True)):
            if chosen[j] and (chosen[j] != d or i in forbidden[j]):
                raise ValueError("Introduced or unprotected control")
            if chosen[j] != d:
                omit.append(i)
            revised.append([tick, kind, phase, chosen[j]])
            controls.append(tick+chosen[j])
        removed[side] = omit
        plans.append((revised, controls+[clocks[j][-1]]))
    decision = compare_controls(*plans, shared, rate)
    for before, k in zip(original, ("a", "b", "b_minus_a"), strict=True):
        for old, row in zip(before, decision["observations"][k]["phases"], strict=True):
            if ((old is None) != (row is None) or row is not None and
                    (old != Fraction(*row[0]) or not _ok(old, Fraction(*row[1]), rate, bounded))):
                raise ValueError("Full-clock projection refused a local change")
    return dict(advisory_only=True, combined_wave_checked=False, playback_changed=False,
                bounded=bounded, omitted=removed, forecast=decision)
