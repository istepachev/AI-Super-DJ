import numpy as np
import pytest

from superdj import onset_aperture as edge, onset_transport as stage


def example(rate, direction):
    step = round(rate*.15)
    grid = [i*step for i in range(5)]
    rng = np.random.default_rng(rate)
    x = rng.normal(0, .0001, (grid[-1], 2)).astype("f")
    phase = direction*round(rate*.009)
    start = grid[2]+phase
    size = round(.02*rate)
    x[start:start+size] += rng.normal(0, .14, (size, 2))*np.hanning(2*size)[size:, None]
    y = np.roll(x, direction*round(.003*rate), axis=0)
    marks = [(t, "unconfirmed", None, 0) for t in grid[:-1]]
    marks[2] = (grid[2], "drums", phase, 0)
    return x, y, marks, grid, grid, rate


@pytest.mark.parametrize("rate", [32000, 44100, 48000, 88200, 96000])
@pytest.mark.parametrize("direction", [-1, 1])
def test_hidden_edge_is_measured_on_both_versions_with_original_denominator(rate, direction):
    args = example(rate, direction)
    unchanged, baseline = stage.preview(*args, protected=[], contacts=[])
    assert baseline["refused"] == [[2, "new_contact"]]
    np.testing.assert_array_equal(args[1], unchanged)
    result, report = stage.preview(*args, protected=[], contacts=[], check_aperture=True)
    assert not report["cleared"] and not report["refused"]
    entry, = report["changed"]
    extra = entry["supplementary"]
    assert extra["supplementary"]
    assert extra["errors"] == [[0, 1], [0, 1]]
    assert extra["phase"] == [args[2][2][2], 1]
    prior, current = extra["before"], extra["after"]
    assert prior["front"] == current["front"] == current["onset"]
    assert prior["onset"]-current["onset"] == entry["shift"]
    for proof in (prior, current):
        assert len(proof["probes"]) == 5
        assert {k for k, _ in proof["controls"]} == {round(rate*s) for s in (-.017, .017, -.0005, .0005)}
    a, b = prior["onset"], current["onset"]
    w = round(.008*rate)
    np.testing.assert_array_equal(args[1][a-w:a+w], result[b-w:b+w])


@pytest.mark.parametrize("defect", ["source", "stamp", "fixed", "dropped"])
def test_any_failed_challenge_keeps_the_unedited_deck(monkeypatch, defect):
    args = example(48000, 1)
    first = edge._read
    readbacks = []

    def damaged(*data):
        value = first(*data)
        readbacks.append(value)
        if len(readbacks) == 5 and defect in ("source", "stamp"):
            value[int(defect == "stamp")] += 1
        if len(readbacks) == 8:
            if defect == "fixed":
                # Deliberately report the same delay relative to the fixed
                # query, ignoring the physically shifted output signal.
                delta = round(.0005*args[-1])
                return [value[0], value[1]+delta, value[2]+delta, value[3]]
            if defect == "dropped":
                return None
        return value

    monkeypatch.setattr(edge, "_read", damaged)
    out, info = stage.preview(*args, protected=[], contacts=[], check_aperture=True)
    assert not info["changed"] and info["refused"] == [[2, "new_contact"]]
    np.testing.assert_array_equal(out, args[1])


def _inputs():
    from tools.preview_subdivisions import pcm_id
    source, deck, events, grid, target, rate = example(44100, -1)
    plan = dict(schema="preflight-subdivision-v1", rate=rate, source_pcm=pcm_id(source),
                deck_pcm=pcm_id(deck), source_frames=grid, output_frames=target,
                cells=list(map(list, events)), contacts=[], protected=[])
    return source, deck, plan


def test_preflight_has_no_access_to_a_master(tmp_path, capsys):
    import json
    import soundfile as sf
    from tools import preview_subdivisions as cli
    source, deck, plan = _inputs()
    clock = tmp_path/"clock.json"
    clock.write_text(json.dumps(plan))
    for name, value in (("x", source), ("y", deck)):
        sf.write(tmp_path/(name+".wav"), value, plan["rate"], subtype="FLOAT")
    args = ["--source", str(tmp_path/"x.wav"), "--deck", str(tmp_path/"y.wav"),
            "--clock", str(clock)]
    assert cli.run(args) == 1
    assert not json.loads(capsys.readouterr().out)["changed"]
    assert cli.run([*args, "--aperture", "--bands"]) == 0
    proof = json.loads(capsys.readouterr().out)
    assert proof["changed"][0]["slot"] == 2 and proof["candidate_pcm"] != proof["deck_pcm"]
    assert not proof["playback_changed"] and not proof["cleared"]
    assert proof["requires_master_readback"] and proof["candidate_only"]
    assert {p.name for p in tmp_path.iterdir()} == {"clock.json", "x.wav", "y.wav"}


@pytest.mark.parametrize("change", ["pcm", "master", "missing", "pin", "contact", "slot", "flag"])
def test_preflight_rejects_relabelled_incomplete_or_injected_data(change):
    from tools import preview_subdivisions as cli
    source, deck, plan = _inputs()
    if change == "pcm":
        deck[5] = 0.
    if change == "master":
        plan["mix_pcm"] = "0"*64
    if change == "missing":
        del plan["contacts"]
    if change == "pin":
        plan["protected"] = [2, 2]
    if change == "contact":
        plan["contacts"] = [True]
    if change == "slot":
        plan["cells"][2].append(17)
    with pytest.raises(ValueError):
        cli.verify(source, deck, plan, bands=1 if change == "flag" else True)
