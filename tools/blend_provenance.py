"""Verify the frozen no-master handoff experiments and their counterfactuals."""
from __future__ import annotations

from collections import Counter
import math
import re

from superdj import onset_review as readings
from superdj.zhilin import reference_profile
from tools.benchmark_isolated_candidates import isolated
from tools.review_dry_pair import identity


MODES = ("rough", "boosted", "foreground")
PROFILE = reference_profile(None)["profile_sha256"]
# Contacts picked for a retrospective ablation. Never use them for prediction.
STRESS = {12: ("b", 40), 27: ("a", 8), 55: ("b", 40)}


def _digest(value):
    if not isinstance(value, str) or re.fullmatch("[0-9a-f]{64}", value) is None:
        raise ValueError("Invalid signal digest")
    return value


def _recipe(specimen, plan):
    recipe = specimen["recipe"]
    if (recipe["profile"] != PROFILE or recipe["advisory_only"] is not True
            or recipe["cleared"] is not False or recipe["playback_changed"] is not False
            or recipe["foreground"] is not True or type(recipe["balanced"]) is not bool
            or recipe["beats"]*4+1 != len(plan["a"]["output_frames"])
            or len(specimen["voices"]) != 2):
        raise ValueError("Unexpected foreground probe")
    for value in specimen["voices"]:
        _digest(value)
    taper = recipe["taper"]
    if recipe["retention"] != (0. if taper is None else .68) or (
            taper is not None and not .16 <= taper <= .38):
        raise ValueError("Changed tail recipe")


def verify(mode, specimen, plan, measured, totals):
    """Check dry recordings, each shift and every negative control."""
    if specimen["profile"] != PROFILE or set(specimen["lanes"]) != {"a", "b"}:
        raise ValueError("Different handoff profile or missing lane")
    _digest(specimen["pcm"])
    if mode == "foreground":
        _recipe(specimen, plan)
    elif mode not in MODES or any(k in specimen for k in ("recipe", "voices", "ablation")):
        raise ValueError("Unexpected probe recipe")
    if specimen.get("middle") != (8 if mode == "boosted" else None):
        raise ValueError("Different middle strength")
    rows = {}
    counts = Counter(signals=1)
    for s in "ab":
        lane = specimen["lanes"][s]
        if lane["pcm"] != plan[s]["deck_pcm"]:
            raise ValueError("Different pre-master decks")
        rows[s] = lane["routes"]
        for item in rows[s]:
            if item is None:
                continue
            bounds = readings.intervals(item, plan["rate"])
            known = bounds["master"] is not None
            counts.update(contacts=1, located=int(known), missing=int(not known))
            for checks, negatives in item[1:]:
                counts.update(probes=len(checks), nulls=len(negatives),
                              false_positive=sum(z[1] is not None for z in negatives))
    if isolated(rows) != isolated(measured) or identity(rows) != specimen["digest"]:
        raise ValueError("Different isolated measurements or shifted readings")
    totals.update(counts)
    return rows


def sensitivity(n, label, name, items, record, rate):
    """Separate the renderer's middle curve, foreground support and final gain."""
    s, index = STRESS[n]
    if (record["sequence"], record["attempt"], record["item"],
            record["side"], record["slot"]) != (n, label, name, s, index):
        raise ValueError("Reordered strength controls")
    plain, boosted, vocal = (items[mode][name] for mode in MODES)
    key = s+str(index)
    if set(vocal["ablation"]) != {key} or not math.isfinite(vocal["boost"]):
        raise ValueError("Missing or unusable ablation")
    extra = vocal["ablation"][key]
    versions = vocal["versions"]
    if set(versions) != {"instrumental", "without", "prolong", "level"} or set(extra) != set(versions):
        raise ValueError("Incomplete instrument controls")
    for value in versions.values():
        _digest(value)
    recipes = record["recipes"]
    if len(recipes) != 9 or not all(type(k) is int and i == k for i, (k, _, _) in enumerate(recipes)):
        raise ValueError("Incomplete middle sweep")
    base = plain["lanes"][s]["routes"][index]
    upper = boosted["lanes"][s]["routes"][index]
    main = vocal["lanes"][s]["routes"][index]
    if (record["plain"] != plain["pcm"] or recipes[0][1] != versions["instrumental"]
            or recipes[0][2] != base or base != extra["instrumental"] or recipes[-1][2] != upper):
        raise ValueError("Cannot reproduce isolated-control observations")
    proof = record["proof"]
    # Repeated evaluation on two numerical stacks. Keep both identities.
    if (type(proof["changed"]) is not int or proof["changed"] < 0
            or not 0. <= proof["rms"] <= proof["peak"] <= 1.e-10
            or (proof["peak"] == 0.) != (proof["changed"] == 0)
            or (proof["changed"] == 0) != (record["plain"] == recipes[0][1])):
        raise ValueError("Independent control did not agree")
    matches = [k for k, h, trial in recipes if _digest(h) == versions["without"]
               and trial == extra["without"]]
    if matches != [record["applied"]] or bool(matches[0]) != vocal["recipe"]["balanced"]:
        raise ValueError("Middle curve differs from the voice-free ablation")

    def interval(trial):
        if trial[0] != base[0]:
            raise ValueError("Different deck in the strength sweep")
        return readings.intervals(trial, rate)["master"]

    return dict(sequence=n, attempt=label, item=name, side=s, slot=index, applied=matches[0],
                difference=proof, by_step=[interval(v) for _, _, v in recipes],
                controls={k: interval(v) for k, v in extra.items()}, foreground=interval(main))
