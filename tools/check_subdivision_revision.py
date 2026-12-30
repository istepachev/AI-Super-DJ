"""Bind each revised deck to its earlier bright and interior proposals."""
from __future__ import annotations

from fractions import Fraction

from superdj import onset_alignment as dual
from superdj import onset_review as checks
from superdj import onset_route as route
from tools import benchmark_subdivision_previews as dry
from tools import review_dual_contacts as contacts
from tools.benchmark_master_readback import _id


def _bounds(other, proof, slot):
    rate = other["rate"]
    _, rows, pins = dry.baseline.audit.unpack(other)
    row = rows[slot]
    if row["role"] != "drums" or proof[slot] is None:
        return []
    span = checks.interval("isolated", proof[slot][0], rate)
    if span is None:
        return []
    return checks._encode(*route.residual(checks.shifted_target(row, slot in pins), span))


def _dual(prior, plan, measured, points, revision, opposite):
    """The allowed interval is recomputed from dry inputs, not the mix."""
    approved = {i: [phase, old, target] for i, phase, old, target in prior.get("moved", [])}
    initial = plan["deck_pcm"]
    changes = {}
    if "joint" not in revision:
        if "manifest" in revision or "prior_joint" in revision:
            raise ValueError("Missing dual-contact report")
    else:
        if (revision["prior_joint"] != initial or not revision["joint"]
                or set(revision["manifest"]) != set(revision["joint"])):
            raise ValueError("Lost a dual-contact measurement")
        for key, proposal in revision["manifest"].items():
            slot = int(key)
            report = revision["joint"][key]
            clock, groups, opposing = contacts.unpack(proposal)
            labels = ("source_pcm", "cells", "source_frames", "output_frames", "rate", "contacts")
            if (str(slot) != key or slot != proposal["slot"] or slot not in approved
                    or any(plan[k] != clock[k] for k in labels)
                    or slot in clock["protected"] or slot in measured["pins"]
                    or not set(plan["protected"])-set(clock["protected"]) <= set(points)
                    or not set(clock["protected"]) <= set(plan["protected"])
                    or clock["deck_pcm"] != measured["deck_pcm"]
                    or proposal["prior_pcm"] != initial or report["slot"] != slot
                    or report["plan_sha256"] != dry._identity(proposal)
                    or report.get("opposing", proposal["opposing"]) != proposal["opposing"]
                    or proposal["opposing"] != _bounds(*opposite, slot)
                    or report["source_pcm"] != plan["source_pcm"]
                    or report["deck_pcm"] != measured["deck_pcm"] or report["prior_pcm"] != initial
                    or report["cleared"] is not False or report["candidate_only"] is not True
                    or report["requires_master_readback"] is not True or report["playback_changed"] is not False):
                raise ValueError("Wrong bound dual-contact evidence")
            if report["status"] == "refused":
                if (report["candidate_pcm"] != initial or not report.get("reason")
                        or "delta" in report or "copy" in report):
                    raise ValueError("Rejected stereo contact was changed")
                continue
            row = route.clock(clock["cells"], clock["source_frames"], clock["output_frames"])[slot]
            x = clock["source_frames"][slot]
            rate, marks = plan["rate"], groups[slot]
            if (row["status"] != "measured" or row["role"] != "drums"
                    or marks != [row["source"]-x] or report["source_contact"] != marks[0]
                    or report["intended"] != row["phase"] or report["status"] != "preview"):
                raise ValueError("Different drum event")
            options = dual.offsets(rate, marks[0], Fraction(*row["phase"]), other_errors=opposing)
            delta = route._integer(report["delta"])
            if (report["opposing"] != proposal["opposing"] or report["choices"] != options
                    or delta not in options or 0 in options
                    or [v[0] for v in report["attempts"]] != options[:options.index(delta)]):
                raise ValueError("Incorrect joint optimum")
            phase, old, target = approved[slot]
            note = report["copy"]
            origin = row["grid"]+delta-x
            actual = origin+row["source"]-row["target"]
            interval = [actual, actual]
            error = route.residual(row, interval)
            if (phase != target or report["phase"] != phase or report["bright"] != phase+delta
                    or report["isolated"] != interval or report["errors"] != checks._encode(*error)
                    or note["phase"] != phase or note["output_phase"] != old-delta
                    or note["shift"] != old-delta-phase or note["index"] != slot-1
                    or note["method"] != "native_stereo" or note["marks"] != marks
                    or note["deck_start"]-note["source_start"] != origin
                    or note["frames"] < round(.030*rate)
                    or not abs(note["gain_db"]) <= 1 or not abs(report["db"]) <= .1
                    or _id(report["candidate_pcm"]) == initial):
                raise ValueError("Unverified stereo copy or substituted timing")
            initial = report["candidate_pcm"]
            changes[slot] = delta
            approved[slot][2] += delta
    if (revision["before_remap"] != initial
            or revision["moved"] != [[k, *decision] for k, decision in approved.items()]):
        raise ValueError("Lost, extra or inconsistent bright revisions")
    return changes


def bind(entry, prior, measured, points, revision, opposite):
    """Return the exact clock used to test the isolated deck and its accepted copies."""
    plan, saved = entry
    before = measured["deck_pcm"]
    prior = prior or {}
    if revision is None:
        if before != saved["candidate"]:
            raise ValueError("Missing changed deck")
        return plan, [], {}
    if (revision["source"] != measured["source_pcm"] or revision["before"] != before
            or _id(revision["after"]) == before
            or revision.get("expanded", {}) != prior.get("expanded", {})):
        raise ValueError("Different input or margin repair")
    shifts = _dual(prior, plan, measured, points, revision, opposite)
    control = revision.get("constraints", {})
    if not set(control) <= {"protect", "fences"}:
        raise ValueError("Unknown guard")
    fixed, fences = control.get("protect", []), control.get("fences", [])
    if (not set(fixed) <= {v["slot"] for v in saved["preview"]["changed"]}
            or any(not 0 <= t < plan["output_frames"][-1] for t in fences)):
        raise ValueError("Invalid additional guard")
    updated = dict(plan, deck_pcm=revision["before_remap"],
                   protected=sorted(set(plan["protected"]) | set(fixed)),
                   contacts=sorted(set(plan["contacts"]) | set(fences)))
    dry.dry.validate(updated)
    report = revision.get("preview", saved["preview"])
    item = dict(preview=report, candidate=revision["after"], report_sha=revision["report_sha"])
    edits = dry.verify(updated, item)
    if not shifts and not control and revision["after"] != saved["candidate"]:
        raise ValueError("Different dry preview samples")
    if (not {w["slot"] for w in edits} <= {w["slot"] for w in saved["preview"]["changed"]}
            or len(points)+sum("supplementary" in w for w in edits)
            != revision["count"]+len(revision.get("expanded", {}))):
        raise ValueError("Unexpected stereo inventory or new edit")
    return updated, edits, shifts
