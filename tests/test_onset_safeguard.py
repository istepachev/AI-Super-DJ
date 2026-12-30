"""Exact paired safeguards at the dry and post-master stages."""
from copy import deepcopy
from fractions import Fraction
import json

import pytest

from superdj import onset_safeguard as safe
from tools import compare_subdivision_trials as cli
from tools import review_dry_pair as dry


def report(a=0, b=0, *, mastered=True, missing=None, pin=False, a_offset=0):
    def proof(side, lag):
        links = []
        for key in ("isolated", "master", "transfer"):
            d = lag if key != "transfer" else 0
            samples = [[i, "direct", [d, d]] for i in (0, -498, 498, -24, 24)]
            if missing == (side, key):
                samples[-1] = [24, "insufficient", None]
            nulls = [] if key == "isolated" else [["insufficient", None] for _ in range(4)]
            links.append([samples, nulls])
        return links if mastered else links[0]

    x = list(range(0, 30000, 6000))
    clocks, records = {}, {}
    for idx, (side, lag) in enumerate(zip("ab", (a, b), strict=True)):
        samples = [[v, "unconfirmed", None, 0] for v in x[:-1]]
        samples[2] = [x[2], "drums", 0 if idx else a_offset, 0]
        clocks[side] = dict(source_frames=x, output_frames=x, cells=samples, pins=[2] if pin else [],
                            source_pcm=side*64, deck_pcm="cd"[idx]*64)
        records[side] = [None, None, proof(side, lag), None]
    if not mastered:
        plan = dict(schema="dry-pair-clock-v1", rate=48000, **clocks)
        return plan, dict(dry.assemble(plan, records), measurements=records)
    output = []
    for side in "ab":
        spec = clocks[side]
        other = clocks["b" if side == "a" else "a"]
        plan = dict(spec, schema="subdivision-path-v1", rate=48000, frames=x[-1],
                    other_pcm=other["deck_pcm"], mix_pcm="e"*64, master_start=0)
        _, rows, _ = cli.path.unpack(plan)
        result = dict(rate=48000, schema="subdivision-path-readback-v1",
                      cleared=False, advisory_only=True, clock_sha256=dry.identity(plan),
                      observations_sha256=dry.identity(records[side]),
                      rows=[dict(w, proof=p) for w, p in zip(rows, records[side], strict=True)])
        output.extend((plan, result))
    return output


@pytest.mark.parametrize("mastered", (True, False))
@pytest.mark.parametrize("a,b", [(-7, 6), (0, 145)])
def test_two_good_individual_clocks_can_make_a_worse_pair(mastered, a, b):
    # First case is across the 250 us boundary, second across 3 ms.
    first = report(b-10, b, mastered=mastered)
    last = report(a, b, mastered=mastered)
    outcome = cli.compare(first, last, mastered=mastered)
    fail = outcome["regressions"]
    assert {v["link"] for v in fail} == (
        {"pair.isolated", "pair.master"} if mastered else {"pair.isolated"})
    assert all(v["slot"] == 2 and v["reason"] == "regressed" for v in fail)
    assert not outcome["cleared"] and not outcome["playback_changed"]


@pytest.mark.parametrize("link", ["isolated", "master", "transfer"])
def test_failed_measurement_cannot_improve_a_score(link):
    old, new = report(30), report(missing=("a", link))
    result = cli.compare(old, new, mastered=True)
    names = {v["link"] for v in result["regressions"]}
    assert names >= {"a."+link, "a.path", "pair.master"}
    assert all(v["reason"] == "lost" for v in result["regressions"])
    reverse = cli.compare(new, old, mastered=True)
    assert reverse["counts"]["a.path"] == {"new": 1}


def test_pins_are_not_fitted_to_output():
    before, after = [report(d, pin=True, a_offset=40) for d in (-40, 0)]
    result = cli.compare(before, after, mastered=True)
    assert result["counts"]["a.path"] == {"regressed": 1}
    with pytest.raises(ValueError, match="locks"):
        cli.compare(before, report(0, a_offset=40), mastered=True)


def test_refuse_modified_clocks_or_observations_even_if_summaries_agree():
    before = report()
    for part in ("opponent", "mixed", "tampered", "slot", "observation"):
        new = deepcopy(before)
        if part == "opponent":
            new[0]["other_pcm"] = "0"*64
        elif part == "mixed":
            new[2]["mix_pcm"] = "0"*64
        elif part == "tampered":
            new[0]["master_start"] = new[2]["master_start"] = 100
        elif part == "slot":
            new[1]["rows"][1]["slot"] = 9
        else:
            new[3]["rows"][2]["proof"][1][0][0][2] = [10, 10]
        with pytest.raises(ValueError):
            cli.compare(before, new, mastered=True)
    bare = report(mastered=False)
    bare[1].pop("measurements")
    with pytest.raises(ValueError, match="detail"):
        cli.compare(bare, bare, mastered=False)


@pytest.mark.parametrize("rate", (32000, 44100, 48000, 96000))
def test_worst_signed_endpoint_and_outlier_bound(rate):
    eps = Fraction(rate, 4000)
    small = Fraction(1, 1000000)
    assert safe._change((-eps, eps), (-eps-small, eps), rate) == "regressed"
    assert safe._change((0, eps), (0, eps), rate) == "retained"
    assert safe._change((0, 12*eps), (0, 12*eps+small), rate) == "regressed"
    assert safe._change((0, 13*eps), (0, 14*eps+small), rate) == "increased_outlier"


@pytest.mark.parametrize("mastered", (True, False))
def test_compare_files(tmp_path, capsys, mastered):
    cli_args = [] if mastered else ["--dry"]
    for flag, group in zip(("--before", "--after"), (report(35, mastered=mastered),
                                                     report(0, mastered=mastered)), strict=True):
        cli_args.append(flag)
        for i, data in enumerate(group):
            p = tmp_path/f"{flag}-{i}.json"
            p.write_text(json.dumps(data), encoding="utf-8-sig")
            cli_args.append(str(p))
    assert cli.run(cli_args) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["master_checked"] is mastered
    assert data["counts"]["a.isolated"] == {"improved": 1}
    assert not data["regressions"] and data["cleared"] is False
