"""Check the first audition choice against frozen post-separation evidence.

Only the candidate row and the sample rate reach the selector. Labels are
known injections. These rows do not run a model or retest source detection.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from superdj.pulse_candidates import listen_first


BANK = Path(__file__).with_name("pulse-choice-v1.json")
DIGEST = "991ba3e091fd9ff62dc920aef843037c2bfac9b3c0a8b130711c92799638dd0e"
RATE = 48000
LIMIT = RATE // 4000
MODES = {"full": 2, "quick": 4}
SPLITS = {"development": "d", "reserve": "h"}


def read_bank(path=BANK):
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Changed candidate evidence")
    return json.loads(data)


def decision(row, selector=listen_first):
    # Never let a candidate modify evidence, learn the label from another
    # mode, or win by inventing a time between the measured samples.
    probe = deepcopy(row)
    picked = selector(probe, RATE)
    if probe != row:
        raise ValueError("Selector changed its input")
    measured = [row.get("frame")] + [p["frame"] for p in row.get("secondary_onsets", ())]
    if picked is not None and (type(picked) is not int or picked not in measured):
        raise ValueError("Unmeasured choice")
    return picked


def compare(truth, previous, picked, tones):
    if truth is None:
        if tones and picked is not None:
            return "extra"
        # A music bed can have a real sound of its own. Flag a change for
        # review, but do not label either answer as a proven false positive.
        return "same" if picked == previous else "review"
    if picked == previous:
        return "same"
    if picked is None:
        return "lost"
    if previous is None or abs(picked-truth) < abs(previous-truth):
        return "closer"
    return "opposite" if abs(picked-truth) == abs(previous-truth) else "worse"


def replay(panels, mode, selector=listen_first):
    field = MODES[mode]
    for scene in panels:
        meter = scene["meter"]
        for i, values in enumerate(scene["rows"]):
            row, prior = values[field:field+2]
            if row["slot"] != i:
                raise ValueError("Mismatched subdivision")
            picked = decision(row, selector)
            truth, kind = values[:2]
            observed = [row.get("frame")] + [p["frame"] for p in row.get("secondary_onsets", ())]
            def hit(t):
                return truth is not None and t is not None and abs(t-truth) <= LIMIT
            yield dict(scene=scene["id"], meter=meter, slot=i, kind=kind, tones=scene["tones"],
                       truth=truth, previous=prior, first=picked, primary=row.get("frame"),
                       primary_hit=hit(row.get("frame")), within=hit(picked),
                       available=any(map(hit, observed)), measured=observed,
                       status=compare(truth, prior, picked, scene["tones"]))


def summarize(rows):
    counts = Counter(r["status"] for r in rows)
    hits = [r for r in rows if r["truth"] is not None]
    controls = [r for r in rows if r["truth"] is None and r["tones"]]
    bed = [r for r in rows if r["truth"] is None and not r["tones"]]
    return dict(positions=len(rows), attacks=len(hits),
                primary=sum(r["primary_hit"] for r in hits),
                first=sum(r["within"] for r in hits),
                exact=sum(r["truth"] == r["first"] for r in hits),
                available=sum(r["available"] for r in hits),
                missed_with_candidate=sum(r["available"] and not r["within"] for r in hits),
                no_candidate=sum(all(x is None for x in r["measured"]) for r in hits),
                negatives=len(controls), extras=sum(r["first"] is not None for r in controls),
                ambient=len(bed), ambient_marks=sum(r["first"] is not None for r in bed),
                statuses=dict(sorted(counts.items())),
                no_regression=bool(rows) and not (counts.keys() - {"same", "closer"}))


def report(panels, details=False):
    result = {}
    for split, prefix in SPLITS.items():
        selected = [p for p in panels if p["id"].startswith(prefix)]
        for mode in MODES:
            rows = list(replay(selected, mode))
            result[f"{split}_{mode}"] = dict(
                summarize(rows), scenes=len(selected),
                parts=[summarize(rows[s::4]) for s in range(4)],
                review=[r for r in rows if details or r["status"] != "same"
                        or (r["truth"] is not None and not r["within"])])
    return result


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", action="store_true", help="Include every measured choice")
    data = report(read_bank(), parser.parse_args(argv).details)
    print(json.dumps(dict(reference=DIGEST, rate=RATE, groups=data), sort_keys=True))
    # Baseline preservation is distinct from finding every injected attack.
    return 0 if all(v["no_regression"] for v in data.values()) else 1


if __name__ == "__main__":
    raise SystemExit(run())
