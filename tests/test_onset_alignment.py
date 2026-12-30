"""Cross-validate paired phase bounds and identify only prior native copies."""
import json

import pytest

import numpy as np
from fractions import Fraction
from superdj import onset_alignment as dual
from superdj import attack_preservation as native


def example(rate=44100, slope=.06, *, phase=.006, slot=4, seed=4738):
    rng = np.random.default_rng(seed)
    hop = round(.137*rate)
    src = [round(.18*rate)+k*hop for k in range(9)]
    dst = [k*round(hop*(1+slope)) for k in range(9)]
    a, b = [rng.normal(scale=.000001, size=(n, 2)).astype("f")
            for n in (src[-1]+round(.18*rate), dst[-1])]
    mark = round(phase*rate)
    size = round(.013*rate)
    wave = rng.choice([-.115, .115], size=size)
    patch = np.column_stack((wave, .65*wave))
    for buf, pos in ((a, src[slot]+mark), (b, dst[slot]+mark-round(.002*rate))):
        buf[pos:pos+len(patch)] += patch
    groups = {slot: [mark]}
    cells = [(x, "drums", mark, 0) if k == slot else (x, "unconfirmed", None, 0)
             for k, x in enumerate(src[:-1])]
    temp, detail = native.review_native(a, b, src[1:-1], dst[1:-1], rate, {slot-1: [mark]})
    assert len(detail["transferred"]) == 1, detail["refused"]
    return (a, b, temp, cells, src, dst, rate), dict(slot=slot, groups=groups, protected=[])


@pytest.mark.parametrize("rate", [32000, 44100, 48000, 88200, 96000, 192000])
def test_joint_bounds_match_exhaustive_enumeration(rate):
    eps = Fraction(rate, 4000)
    for bias in (Fraction(0), eps, -eps, eps+1, 2*eps, -2*eps, eps-Fraction(1, 3), 2*eps+1):
        for other in ((), (-eps, eps), (eps, eps), (-eps/4, -eps/8)):
            actual = dual.offsets(rate, -51, bias-51, other_errors=other)
            brute = []
            for shift in range(-50, 51):
                drum = shift-bias
                errors = [abs(shift), abs(drum)] + [abs(drum-b) for b in other]
                if max(errors) <= eps:
                    brute.append((max(errors), sum(errors), abs(shift), shift))
            assert actual == [v[-1] for v in sorted(brute)]


@pytest.mark.parametrize("rate", [32000, 44100, 48000, 88200, 96000])
@pytest.mark.parametrize("phase", [.006, -.006])
def test_safe_retiming_preserves_both_fronts_and_stereo_pcm(rate, phase):
    args, kw = example(rate, phase=phase)
    a, b, prior, cells, x, y, _ = args
    old = [p.copy() for p in (a, b, prior)]
    result, report = dual.preview_alignment(*args, **kw)
    assert report["status"] == "preview"
    assert report["candidate_only"] and not report["cleared"]
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    d = report["delta"]
    assert 0 < abs(d)*4000 <= rate
    assert report["bright"] == report["phase"]+d
    assert abs(report["source_contact"]-Fraction(*report["intended"]))*4000 > rate
    assert all(abs(Fraction(*e))*4000 <= rate for e in report["errors"])
    for after, before in zip((a, b, prior), old, strict=True):
        assert np.array_equal(after, before)
    patch = report["copy"]
    l, k, n = patch["source_start"], patch["deck_start"], patch["frames"]
    assert k-l == y[4]+d-x[4]
    assert np.array_equal(result[k:k+n], a[l:l+n])
    idx = np.flatnonzero(np.any(result != prior, axis=1))
    assert y[3] < idx[0] < idx[-1] < y[5]


@pytest.mark.parametrize("case", ["protected", "rival", "unconfirmed", "bass", "early",
                                   "wrong_copy", "single_sample", "impossible", "contact"])
def test_no_fallback_when_evidence_is_incomplete(case):
    args, kw = example()
    a, b, prior, cells, x, y, rate = args
    k = kw["slot"]
    if case == "protected":
        kw["protected"] = [k]
    elif case == "rival":
        kw["groups"][k].append(99)
    elif case in ("bass", "unconfirmed"):
        cells[k] = (x[k], case, None if case == "unconfirmed" else cells[k][2], 0)
    elif case == "early":
        cells[k] = (x[k], "drums", cells[k][2]-1, 0)
    elif case == "wrong_copy":
        prior[:] = b
    elif case == "single_sample":
        prior[y[k]-round(.014*rate), 1] += .00001
    elif case == "impossible":
        kw["other_errors"] = (Fraction(20), Fraction(20))
    elif case == "contact":
        kw["contacts"] = [y[k]]
    result, report = dual.preview_alignment(*args, **kw)
    assert report["status"] == "refused" and not report["cleared"]
    assert np.array_equal(prior, result)
    assert not np.shares_memory(prior, result)


def test_opposing_error_changes_optimum_or_blocks_change():
    args, kw = example()
    _, plain = dual.preview_alignment(*args, **kw)
    _, paired = dual.preview_alignment(*args, **kw, other_errors=(Fraction(3), Fraction(3)))
    assert paired["delta"] > plain["delta"]
    for value in paired["errors"]:
        assert abs(Fraction(*value)-3)*4000 <= args[-1]
    args, kw = example(slope=.02)
    _, result = dual.preview_alignment(*args, **kw)
    assert result["reason"] == "already_feasible"


def test_invalid_clocks_and_aliases():
    args, kw = example()
    a, b, prior, cells, x, y, rate = args
    for invalid in [(-1,), (2, 1), (Fraction(2), Fraction(-2)), (4., 7.)]:
        with pytest.raises(ValueError):
            dual.preview_alignment(*args, **kw, other_errors=invalid)
    for changes in (dict(slot=True), dict(slot=0), dict(contacts=[-1]),
                    dict(protected=[len(cells)]), dict(groups={4: [False]})):
        with pytest.raises(ValueError):
            dual.preview_alignment(*args, **(kw | changes))
    for wrong in (b, prior[:-1], prior.astype("d"), np.full_like(prior, np.nan)):
        with pytest.raises(ValueError):
            dual.preview_alignment(a, b, wrong, cells, x, y, rate, **kw)
    with pytest.raises(ValueError):
        dual.offsets(rate, -11, 0.)


def prepare_request(args, kw):
    from tools.review_deck_transport import pcm_id

    a, b, prior, cells, x, y, rate = args
    clock = dict(schema="preflight-subdivision-v1", source_pcm=pcm_id(a), deck_pcm=pcm_id(b),
                 rate=rate, source_frames=x, output_frames=y, cells=[list(c) for c in cells],
                 protected=kw["protected"], contacts=[])
    return dict(schema="dual-contact-v1", clock=clock, prior_pcm=pcm_id(prior), slot=kw["slot"],
                groups=[[k, v] for k, v in kw["groups"].items()], opposing=[[0, 1], [1, 3]])


def test_cli_binds_all_three_inputs(tmp_path, capsys):
    import soundfile as sf
    from tools import review_dual_contacts as tool

    args, kw = example()
    plan = prepare_request(args, kw)
    new, proof = tool.verify(*args[:3], plan)
    assert proof["status"] == "preview"
    assert proof["requires_master_readback"] and not proof["playback_changed"]
    assert tool.pcm_id(new) == proof["candidate_pcm"] != plan["prior_pcm"]
    path = tmp_path/"clock.json"
    path.write_text(json.dumps(plan), encoding="utf-8-sig")
    cli = ["--plan", str(path)]
    for data, key in zip(args[:3], ("source", "deck", "preview"), strict=True):
        wav = tmp_path/(key+".wav")
        sf.write(wav, data, args[-1], subtype="FLOAT")
        cli += ["--"+key, str(wav)]
        old = data[4, 0]
        data[4, 0] += .005
        with pytest.raises(ValueError, match="Different"):
            tool.verify(*args[:3], plan)
        data[4, 0] = old
    assert tool.run(cli) == 0
    assert json.loads(capsys.readouterr().out) == proof


def test_reject_ambiguous_request():
    from tools import review_dual_contacts as tool

    args, kw = example()
    plan = prepare_request(args, kw)
    for malformed in (dict(groups=plan["groups"]*2), dict(groups=[[4, [1, 1]]]),
                      dict(opposing=[[1, 0]]), dict(opposing=[[1, -3], [0, 1]]),
                      dict(opposing=[[1, 1], [0, 1]]), dict(slot=True),
                      dict(opposing=[[1, 3]]), dict(protected=[])):
        with pytest.raises(ValueError):
            tool.unpack(plan | malformed)
