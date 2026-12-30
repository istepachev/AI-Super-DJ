"""An independent two-listener panel for disputed native attacks.

No estimate is a target. Hide all measured positions, window names, titles
and explanations during labelling. Compare each estimate only *after*
adjudication and retain all source aliases and unresolved assessments.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
from itertools import accumulate
import json
from pathlib import Path

from tools import benchmark_native_contexts as contexts
from tools import pulse_replay_inputs as replay
from tools import review_failed_quarters as quarters


RATE = 48000
MID = 43200
RADIUS = 4320
HEADER = ["item", "first_sample", "last_sample", "role"]
ROLES = {"drums", "bass", "other", "absent", "multiple", "uncertain"}
REPLAY = "46d97a5bdc63d9712ac9596b0dbf34bb9a24352908a6ce0792212237501db895"


def digest(data):
    raw = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def catalog():
    """Unify equal source instants while retaining every historical observation."""
    cases = {v["key"]: v for v in contexts.read_cases()}
    rows = {}

    def record(sha, frame, crop, group, label, slot, old, new):
        key = sha, frame
        item = rows.setdefault(key, dict(source=sha, centre=frame, crop=crop, aliases=[]))
        item["aliases"].append([group, label, slot, old, new])

    for code, lane in quarters.read_pairs().items():
        source = cases[code]
        if list(accumulate(source["clock"])) != [v["guide"] for v in lane]:
            raise ValueError("Incompatible historical clocks")
        controls = [i for i in range(0, len(lane), 4) if lane[i]["kind"] == "drums"
                    and any(a == "drums" for a, _ in lane[i]["sounds"])]
        # Two measured contacts per deck to avoid disclosing that every
        # excerpt is a disagreement. They are NOT assumed ground truth.
        def preference(i):
            values = [t for _, t in lane[i]["sounds"]]
            return lane[i]["gap"], max(values)-min(values) > 12, digest([code, i])

        controls = sorted(controls, key=preference)[:2]
        for i in range(0, len(lane), 4):
            w = lane[i]
            if i in controls:
                kind = "reference"
                after = next(t for a, t in w["sounds"] if a == "drums")
            elif w["gap"] and not w["sounds"]:
                kind, after = "uncertain", None
            else:
                continue
            record(source["sha256"], w["guide"], source["crops"][0][:3],
                   kind, code, i, None, after)
    windows = {v["window"]: v for v in replay.read_clocks()}
    raw = Path(__file__).with_name("pulse-replay-v2.json").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != REPLAY:
        raise ValueError("Different historical observations")
    for win, i, old, new, *_ in json.loads(raw)["changes"]:
        if old is not None and new is not None and abs(new-old)*1000 <= 3*RATE:
            continue
        lane = windows[win]
        record(lane["source_sha256"], lane["guides"][i],
               [lane["lo"], lane["stop"], lane["source_pcm"]],
               "lost" if new is None else "moved", win, i, old, new)
    return list(rows.values())


def adjudicate(one, two):
    """Samples are absolute on the original stereo clock, bounds inclusive."""
    if one is None or two is None:
        return "incomplete", None
    if one[0] != two[0]:
        return "different_roles", None
    if one[0] in {"absent", "multiple", "uncertain"}:
        return one[0], None
    lo = min(one[1], two[1])
    hi = max(one[2], two[2])
    if (hi-lo)*4000 > RATE:
        return "different_times", [lo, hi]
    return one[0], [lo, hi]


def _integer(value):
    if not value.isascii() or not value.isdecimal() or len(value) > 8:
        raise ValueError("Use integer sample positions")
    return int(value)


def parse(form, mapping):
    if not form or form[0] != HEADER:
        raise ValueError("Wrong listener form")
    out = {}
    seen = set()
    for key, first, last, role in form[1:]:
        if key in seen or key not in mapping:
            raise ValueError("Duplicate or unknown item")
        seen.add(key)
        index, start, _ = mapping[key]
        if index in out:
            raise ValueError("Duplicate source")
        role = role.strip()
        if not role and not first and not last:
            out[index] = None
        elif role in {"multiple", "absent", "uncertain"} and not first and not last:
            out[index] = (role, None, None)
        elif role in {"drums", "bass", "other"}:
            a, b = _integer(first), _integer(last)
            if not MID-RADIUS <= a <= b <= MID+RADIUS:
                raise ValueError("Mark outside the central interval")
            out[index] = (role, start+a, start+b)
        else:
            raise ValueError("Do not guess a time for an ambiguous sound")
    if seen != set(mapping):
        raise ValueError("Incomplete form, leave unused rows empty")
    return out


def _distance(value, target, span):
    if value is None:
        return "not_observed"
    error = max(abs(target+value-t) for t in span)
    return ("within_250us" if error*4000 <= RATE else
            "within_3ms" if error*1000 <= 3*RATE else "over_3ms")


def score(bank, answers):
    if len(answers) != 2 or any(set(a) != set(range(len(bank))) for a in answers):
        raise ValueError("Need both complete inventories")
    totals, judged, rows = Counter(), Counter(), []
    for i, item in enumerate(bank):
        state, span = adjudicate(answers[0][i], answers[1][i])
        totals[state] += 1
        comparisons = []
        if state in {"drums", "bass", "other"}:
            for group, name, slot, old, new in item["aliases"]:
                # An accuracy comparison requires an actual old and new
                # observation scheme. The other clips serve blind review.
                if group in {"lost", "moved"}:
                    verdicts = [_distance(x, item["centre"], span) for x in (old, new)]
                    comparisons.append([name, slot, *verdicts])
                    judged[(state, *verdicts)] += 1
        rows.append(dict(index=i, state=state, span=span, aliases=item["aliases"], scores=comparisons))
    return dict(advisory_only=True, cleared=False, playback_changed=False,
                events=totals, comparisons=[[*k, v] for k, v in sorted(judged.items())], rows=rows)


def assess(folder, *, check_audio=True):
    from tools.prepare_listener_review import verify
    items = catalog()
    key = json.loads((folder/"index.json").read_text("utf-8-sig"))
    verify(items, key, folder, check_audio=check_audio)
    observations = []
    for name in ("A", "B"):
        with (folder/name/"marks.csv").open("r", encoding="utf-8-sig", newline="") as src:
            observations.append(parse(list(csv.reader(src, delimiter=";")), key["maps"][name]))
    return score(items, observations)


def run(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--detail", action="store_true")
    args = cli.parse_args(argv)
    result = assess(args.folder)
    if not args.detail:
        del result["rows"]
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return int(result["events"]["incomplete"] > 0)


if __name__ == "__main__":
    raise SystemExit(run())
