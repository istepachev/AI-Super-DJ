"""Source-only order for the full check of a transition.

Keep the existing first quarter intact. Then inspect every still-unseen
required view, the largest native phase offsets, a second block in learned
order, local changes above 3 ms, all stamped events and every remaining beat. None of these lists is an
approval, a measured outcome, or permission to shorten the final check.
"""
from __future__ import annotations

from numbers import Integral
from math import isfinite


def inspection_stages(features, order):
    """Partition a permutation of interior beat numbers without omissions."""
    size = len(features)
    if (not size or len(order) != size or any(
            not isinstance(i, Integral) or isinstance(i, bool) for i in order)
            or set(order) != set(range(1, size+1))):
        raise ValueError("Expected complete interior beat order")
    signed = [abs(float(p["signed"])) for p in features]
    required = [p["front_count"] for p in features]
    if (not all(isfinite(x) for x in signed) or any(
            not isinstance(v, Integral) or isinstance(v, bool) or not 0 <= v <= 4
            for v in required)):
        raise ValueError("Invalid source timing features")
    n = (size+3)//4
    seen = set()

    def take(members):
        block = []
        for i in members:
            if i not in seen:
                block.append(int(i))
                seen.add(int(i))
        return block

    by_offset = sorted(range(1, size+1), key=lambda i: -signed[i-1])
    # A missing timestamp does not make the position disappear. Test it
    # last unless a required view or the original priority map needs it.
    def stamped(i):
        return features[i-1].get("source_shift") is not None

    stages = {"first": take(order[:n]),
              "required": take(i for i in order if required[i-1]),
              "offset": take(by_offset[:n]),
              "extended": take(i for i in order[n:2*n] if stamped(i)),
              "jumps": take(i for i in order if stamped(i) and features[i-1]["jump"] > .003),
              "stamped": take(i for i in order if stamped(i)),
              "remaining": take(order)}
    return dict(model="source-inspection-v2", advisory_only=True,
                output_measured=False, all_beats_required=True,
                stages=stages, order=[v for part in stages.values() for v in part])
