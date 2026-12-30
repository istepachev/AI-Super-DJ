"""End-to-end route clocks, subtractive evidence and portable negative controls."""
from copy import deepcopy
import json

import numpy as np
import pytest
import soundfile as sf

from superdj import onset_review as checks
from tools import review_subdivision_path as cli


def _proof(lag=0):
    return [[[[d, "direct", [k, k]] for d in (0, -498, 498, -24, 24)],
             [["insufficient", None] for _ in range(4 if i else 0)]]
            for i, k in enumerate((lag, lag, 0))]


def _row(i=1):
    return dict(slot=i, role="drums", status="measured", source=4800, target=4910,
                grid=4800, phase=[110, 1])


def test_a_preexisting_contact_lock_and_the_original_mapping_are_both_visible():
    item = checks.describe(_row(), _proof(-110), 48000, True)
    assert item["phase"] == [110, 1] and item["intended_phase"] == [0, 1]
    assert item["vs_stretch"] == "within_3ms"
    assert item["verdict"] == item["master"]["vs_grid"] == "within_250us"
    assert item["master"]["grid_samples"] == [0, 0]
    assert checks.describe(_row(), _proof(-110), 48000)["verdict"] == "within_3ms"
    with pytest.raises(ValueError):
        checks.describe(dict(_row(), role="other"), _proof(), 48000, True)


def test_different_signs_can_fail_paired_timing_with_two_individual_passes():
    a, b = [checks.describe(_row(0), _proof(k), 48000) for k in (-8, 8)]
    assert a["verdict"] == b["verdict"] == "within_250us"
    result = checks.compare([a], [b], 48000)[0]
    assert result["grid_samples"] == [16, 16] and result["verdict"] == "within_3ms"
    bad = dict(b, verdict="no_transfer_match")
    assert checks.compare([a], [bad], 48000) == [dict(slot=0, verdict="unknown")]
    with pytest.raises(ValueError):
        checks.compare([a], [dict(b, grid=4801)], 48000)


def test_interval_arithmetic_accounts_for_uncertainty_at_both_ends():
    pa, pb = _proof(), _proof(8)
    for k in (0, 1):
        pa[k][0][2][2][0] = -5
        pb[k][0][2][2][1] = 9
    a, b = [checks.describe(_row(0), p, 48000) for p in (pa, pb)]
    assert checks.compare([a], [b], 48000)[0]["grid_samples"] == [8, 14]


@pytest.mark.parametrize("kind", ["bad_status", "missing", "extra", "lag", "swap",
                                  "order", "width", "false_type", "missing_null"])
def test_corrupt_votes_are_rejected(kind):
    data = _proof()
    if kind == "bad_status":
        data[1][0][2][1] = "conflict"
    elif kind == "missing":
        data[1][0].pop()
    elif kind == "extra":
        data.append(data[1])
    elif kind == "lag":
        data[1][0][1][2] = [1900, 1900]
    elif kind == "swap":
        data[2][0][0][1] = "independent_bands"
    elif kind == "order":
        data[0][0].reverse()
    elif kind == "width":
        data[0][0][0][2] = [0, 13]
    elif kind == "false_type":
        data[0][0][1][2] = [False, 0]
    else:
        data[2][1].clear()
    with pytest.raises(ValueError):
        checks.intervals(data, 48000)


def test_one_missing_vote_or_one_false_positive_withholds_the_decision():
    data = _proof()
    data[1][1][2] = ["direct", [0, 0]]
    assert checks.intervals(data, 48000)["master"] is None
    data = _proof()
    data[0][0][-1][1:] = ["conflict", None]
    assert checks.intervals(data, 48000)["isolated"] is None
    data = _proof()
    data[2][0][-1][2] = [13, 13]
    assert checks.intervals(data, 48000)["transfer"] is None


def _example():
    rng = np.random.default_rng(42)
    a, b = [rng.normal(0, .04, (24000, 2)).astype("f") for _ in range(2)]
    shifted = np.roll(a, 16, axis=0)
    mix = .4*shifted+.55*b
    variable = (a, shifted, b, mix)
    ticks = [0, 6000, 12000, 18000, 24000]
    plan = dict(schema="subdivision-path-v1", rate=48000, master_start=500, frames=24000,
                source_frames=ticks[:], output_frames=ticks, pins=[],
                cells=[[0, "drums", -3, 0], [6000, "unconfirmed", None, 0],
                       [12000, "drums", 0, 0], [18000, "other", 100, 0]])
    for data, key in zip(variable, ("source_pcm", "deck_pcm", "other_pcm", "mix_pcm")):
        plan[key] = cli.pcm_id(data)
    return variable, plan


def test_cli_seeks_the_actual_master_and_retains_all_rows(tmp_path, capsys):
    data, plan = _example()
    args = []
    for key, pcm in zip(("source", "deck", "other", "master"), data):
        file = tmp_path/(key+".wav")
        if key == "master":
            pcm = np.pad(pcm, ((500, 300), (0, 0)))
        sf.write(file, pcm, plan["rate"], subtype="FLOAT")
        args += ["--"+key, str(file)]
    spec = tmp_path/"clock.json"
    spec.write_text(json.dumps(plan), encoding="utf-8-sig")
    assert cli.run(args+["--clock", str(spec)]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["advisory_only"] and not result["cleared"]
    assert result["counts"] == {"outside_clip": 1, "unconfirmed": 1, "within_3ms": 2}
    assert result["rows"][2]["master"]["grid_samples"] == [16, 16]
    assert len(result["rows"][2]["proof"]) == 3
    assert result["review"] == [0, 1, 2, 3]


@pytest.mark.parametrize("bad", ["shape", "length", "points", "duplicate", "absent", "digest"])
def test_clock_and_identity_checks_precede_any_measurement(bad, monkeypatch):
    data, plan = _example()
    plan = deepcopy(plan)
    if bad == "shape":
        plan["cells"].pop()
    elif bad == "length":
        plan["output_frames"][-1] += 1
    elif bad == "points":
        plan["points"] = []
    elif bad == "duplicate":
        plan["pins"] = [2, 2]
    elif bad == "absent":
        plan["pins"] = [1]
    else:
        plan["mix_pcm"] = plan["other_pcm"]
    monkeypatch.setattr(cli.route, "follow", lambda *args: pytest.fail("unvalidated input"))
    with pytest.raises(ValueError):
        cli.review(*data, plan)


def test_all_unobserved_positions_keep_their_slots_without_claiming_a_vote(monkeypatch):
    from tools.review_master_attacks import validate
    data, plan = _example()
    plan["cells"] = [[i, "unconfirmed", None, 0] for i in plan["source_frames"][:-1]]
    manifest, rows, locked = cli.unpack(plan)
    assert not manifest["points"] and len(rows) == 4 and not locked
    with pytest.raises(ValueError):
        validate(manifest)  # a point-only audit still requires real points
    monkeypatch.setattr(cli.route, "follow", lambda *args: pytest.fail("no source event"))
    result = cli.review(*data, plan)
    assert result["review"] == [0, 1, 2, 3]
    assert result["counts"] == {"unconfirmed": 4}
    assert all(v["proof"] is None for v in result["rows"])
    assert not result["cleared"]
