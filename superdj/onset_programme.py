"""Five independent deck readings on the renderer's real pre-handoff clock.

The source map stores positions in the complete prepared track. The pair
lives on a common transition clock. Project and round on the full clock
first, then subtract the transition origin from both integer positions.
In particular, a fractional prediction at a half sample keeps its original
tie-break even if the overlap starts at an odd sample.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json

from . import onset_dry as dry
from . import onset_route as route


_SCHEMA = "programme-dry-1"


def _digest(obj):
    raw = json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _rows(section, frames, output):
    cells, grid, phases = section["cells"], section["target_frames"], section["exact_phase"]
    frames, output = route._integer(frames), route._integer(output)
    if not cells or len(cells) % 4 or frames < 1 or output < 1:
        raise ValueError("Incomplete programme clock")
    rows = []
    for i, (cell, tick, phase) in enumerate(zip(cells, grid, phases, strict=True)):
        _, sample, reason, dual, _ = cell
        tick = route._integer(tick)
        if tick < 0 or i and tick <= grid[i-1] or type(dual) is not bool:
            raise ValueError("Invalid programme tick")
        if dual != (phase is not None):
            raise ValueError("Inconsistent two-signal phase")
        status = "outside_clip" if reason == "outside_clip" else "unconfirmed"
        target = None
        if dual:
            top, bottom = map(route._integer, phase)
            if bottom <= 0 or not 0 <= route._integer(sample) < frames or status == "outside_clip":
                raise ValueError("Invalid source clock")
            target = round(tick+Fraction(top, bottom))
            status = "measured" if 0 <= target < output else "outside_output"
        rows.append(dict(slot=i, role="drums" if dual else "unconfirmed",
                         source=sample, status=status, phase=phase, grid=tick, target=target))
    return rows


def _window(f, at, radius):
    from .pulse_map import _read
    start = max(0, at-radius)
    return _read(f, start, min(f.frames, at+radius)), at-start


def capture(source, rendered, section, rate):
    """Keep only integer measurements. Never retain a full decoded track."""
    rate = route._integer(rate)
    if any(f.channels != 2 or f.samplerate != rate for f in (source, rendered)):
        raise ValueError("Wrong programme audio")
    if not 32000 <= rate <= 192000:
        return dict(unavailable="unsupported_rate")
    if "exact_phase" not in section:
        return dict(unavailable="no_exact_phase")
    rows = _rows(section, source.frames, rendered.frames)
    radius = round(rate*.097)
    search = radius+round(rate*.010375)
    probes = []
    for row in rows:
        if row["status"] != "measured":
            probes.append(None)
            continue
        x, i = _window(source, row["source"], radius)
        y, j = _window(rendered, row["target"], search)
        probes.append(dry.read_contact(x, y, i, j, rate))
    data = dict(schema=_SCHEMA, rate=rate, source_frames=source.frames,
                deck_frames=rendered.frames, clock=_digest(rows), probes=probes)
    return dict(data, digest=_digest(data))


def _pins(warp, role, rows, rate):
    """Only explicit verified interior translations change the expected phase."""
    corrections = warp.get("verified_interior_translations")
    if not corrections:
        return []
    if (corrections.get("source_clock_changed") is not False
            or corrections.get("unchanged_quarter_observations") is not True
            or corrections.get("combined_wave_checked") is not False):
        raise ValueError("Unverified programme translation")
    matches = {v[0]: v[1] for v in warp["rendered_subdivisions"][role]["measured"]
               if v[4] and v[2] == 0}
    out = []
    for item in corrections["events"]:
        if item["role"] not in ("head", "tail"):
            raise ValueError("Invalid translation role")
        if item["role"] != role:
            continue
        n = route._integer(item["slot"])
        if (not 0 <= n < len(rows) or not n % 4 or n in out
                or rows[n]["status"] != "measured"
                or not 0 < abs(route._integer(item["shift"]))*1000 <= 3*rate
                or route._integer(item["target"]) != rows[n]["grid"]
                or matches.get(n) != rows[n]["grid"]
                or item["method"] != warp["source_subdivisions"]["roles"][role]["cells"][n][2]):
            raise ValueError("Inconsistent programme translation")
        out.append(n)
    return sorted(out)


def _side(warp, role, rate, proof):
    stamp = dict(proof)
    digest = stamp.pop("digest", None)
    if digest != _digest(stamp) or stamp["schema"] != _SCHEMA or stamp["rate"] != rate:
        raise ValueError("Mismatched programme readings")
    section = warp["source_subdivisions"]["roles"][role]
    rows = _rows(section, stamp["source_frames"], stamp["deck_frames"])
    if stamp["clock"] != _digest(rows):
        raise ValueError("Changed programme clock")
    pins = _pins(warp, role, rows, rate)
    origin = rows[0]["grid"]
    for row in rows:
        row["grid"] -= origin
        if row["target"] is not None:
            row["target"] -= origin
    return rows, stamp["probes"], pins


def pair(outgoing, incoming, rate):
    """Audit the original two-signal clicks while keeping listening foci separate."""
    sides = [(outgoing, "tail"), (incoming, "head")]
    proofs = [warp["rendered_subdivisions"][role].get("audition", {}).get("isolated")
              for warp, role in sides]
    if not any(proofs):
        return
    if not all(proofs) or any("unavailable" in proof for proof in proofs):
        return dict(advisory_only=True, cleared=False, master_checked=False,
                    unavailable=[(p or {}).get("unavailable", None if p else "not_requested")
                                 for p in proofs])
    a, b = [_side(warp, role, rate, p) for (warp, role), p in zip(sides, proofs)]
    report = dry.assess(a, b, rate)
    report["origins"] = [warp["source_subdivisions"]["roles"][role]["target_frames"][0]
                         for warp, role in sides]
    report["receipts"] = [p["digest"] for p in proofs]
    return report
