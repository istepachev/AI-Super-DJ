"""Additional stereo listening markers. Never substitute them for a drum vote."""
from __future__ import annotations

from .attack_arbitration import conflict
from .onset_bass_profile import bass_contact
from .onset_broadband import directional_burst
from .onset_burst import noise_start
from .onset_decay import decay_contact
from .onset_empty import isolated_step
from .onset_harmonic import harmonic_contact, resonance_contact
from .onset_low_body import low_contact
from .onset_noise_edge import noise_edge
from .onset_precursor import burst_jump
from .onset_projection import predicted_contact
from .onset_spatial import spatial_sweep
from .onset_step import bass_step
from .onset_timbre import corner_contact


def _observe(source, guide, width, prior, rate):
    tonal = corner_contact(source, guide, width, prior, rate, check_polarity=True)
    burst = noise_start(source, guide, width, prior, rate)
    sweep = spatial_sweep(source, guide, width, prior, rate)
    observations = [v for v in (tonal, burst, sweep) if v is not None]
    if not observations:
        proposal = noise_edge(source, guide, width, prior, rate)
        if proposal is None and prior is None:
            # Empty cells must pass the complete scan at every guide shift.
            # A local edge can veto a different timing but never stand in for
            # that full search. Keep all the local evidence if it agrees.
            proposal = isolated_step(source, guide, width, rate)
            if proposal is not None:
                local = bass_step(source, guide, width, None, rate)
                if local is not None:
                    proposal = dict(proposal, local=local,
                                    trials=proposal["trials"]+local["trials"])
        elif proposal is None:
            proposal = bass_step(source, guide, width, prior, rate)
            if proposal is None:
                proposal = burst_jump(source, guide, width, prior, rate)
        if proposal is None:
            proposal = decay_contact(source, guide, width, prior, rate)
        if proposal is None:
            proposal = harmonic_contact(source, guide, width, prior, rate)
        if proposal is None:
            proposal = bass_contact(source, guide, width, prior, rate)
        if proposal is None:
            proposal = resonance_contact(source, guide, width, prior, rate)
        if proposal is None and prior is not None:
            proposal = directional_burst(source, guide, width, prior, rate)
        if proposal is None:
            proposal = low_contact(source, guide, width, prior, rate)
        if proposal is None:
            proposal = predicted_contact(source, guide, width, prior, rate)
        if proposal is not None:
            observations.append(proposal)
    return observations


def recheck_contact(source, guide, width, prior, rate):
    """Repeat the entire search from both displaced starts on the same PCM."""
    first = _observe(source, guide, width, prior, rate)
    if not first:
        return
    step = round(.0005*rate)
    additional = [_observe(source, guide+dx, width, prior, rate) for dx in (-step, step)]
    methods = [p["method"] for p in first]
    if any([p["method"] for p in group] != methods for group in additional):
        return
    trials = [t for group in (first, *additional) for mark in group for t in mark["trials"]]
    if (not trials or (max(trials)-min(trials))*4000 > rate or
            not all(2*abs(t-guide) < width for t in trials)):
        return
    if methods == ["resonance"]:
        lengths = [v["rise"] for group in (first, *additional) for v in group[0]["views"]]
        if max(trials)-min(trials) > 1 or (max(lengths)-min(lengths))*8000 > rate:
            return
    return dict(first[0], trials=trials, corroboration=first[1:], rechecks=additional,
                shifts=[-step, step])


def inspect_remaining(source, guides, cells, rate, *, observations=None):
    """Run only after completing the original listening pass and arbitration.

    A previous disagreement, veto or protected mark is conclusive here.
    Timing references in the original records remain unchanged.
    """
    for i, cell in enumerate(cells):
        if (cell["status"] != "unchanged" or len(guides) < 2 or
                cell.get("stereo_veto") or "refused_proposal" in cell or
                cell["original"] != cell["first"]):
            continue
        guide = int(guides[i])
        width = min(abs(guide-int(guides[k])) for k in (i-1, i+1) if 0 <= k < len(guides))
        result = recheck_contact(source, guide, width, cell["original"], rate)
        if result is not None:
            if observations is not None:
                veto = conflict(source, rate, cell["original"], observations[i].get("reason"), result)
                if veto:
                    cell.update(refused_proposal=result, stereo_veto=veto)
                    continue
            cell.update(status="source_only", first=result["frame"], proposal=result)
