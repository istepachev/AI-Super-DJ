"""Resolve repeated measurements without inventing an absent physical attack.

A legacy anchor may be a musical accent rather than a confirmed drum.
Never count such a fallback as a newly detected kick. Unchanged manual
points and independently verified repeated-waveform anchors have priority.
"""
from numbers import Integral


def _sample(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("Expected a non-negative sample index")
    return int(value)


def choose_anchor(estimate, prior, rate, *, locked=False):
    """Return an observed frame, the decision and any disputed alternative.

    The consensus is computed on the source, before a deck is warped. Large
    disagreements can be two real hits. Retain the previous selection for
    those cases and expose the alternative for review instead of quantizing it.
    """
    rate = _sample(rate)
    if not 16000 <= rate <= 192000:
        raise ValueError("Invalid sample rate")
    if prior is not None:
        prior = _sample(prior)
    frame = estimate["frame"]
    votes = _sample(estimate["votes"])
    count = _sample(estimate["contexts"])
    if not 3 <= count <= 9 or votes > count or locked and prior is None:
        raise ValueError("Invalid vote count or empty lock")
    if frame is None:
        if votes:
            raise ValueError("Votes without a measurement")
        return dict(frame=prior, decision="previous" if prior is not None else "unresolved",
                    competing=None)
    frame = _sample(frame)
    observed = sorted(_sample(t) for t in estimate["frames"])
    span = _sample(estimate["span_samples"])
    if (estimate["reason"] != "repeatable" or votes <= count//2 or
            not votes <= len(observed) <= count or span*1000 > rate or
            not any(group[-1]-group[0] == span and frame in group
                    for group in (observed[i:i+votes] for i in range(len(observed)-votes+1)))):
        raise ValueError("Invalid consensus evidence")
    if prior == frame:
        return dict(frame=frame, decision="unchanged", competing=None)
    if locked:
        return dict(frame=prior, decision="locked", competing=frame)
    # Do not let a weak majority overrule a reviewed event. For a missing
    # event require a tight, repeated observation at the same sample clock.
    if votes*5 < count*4 or span*1000000 > rate*750:
        return dict(frame=prior, decision="uncertain", competing=frame)
    if prior is not None and abs(frame-prior)*1000 > rate*10:
        return dict(frame=prior, decision="two_fronts", competing=frame)
    return dict(frame=frame, decision="refined" if prior is not None else "recovered",
                competing=None)
