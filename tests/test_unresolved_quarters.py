"""An empty beat is a question, not a time inherited from a guide or a peer."""
from collections import Counter, defaultdict
import gzip

import numpy as np
import pytest

from tools import review_unresolved_quarters as rq


def test_catalogue_covers_original_and_additional_physical_quarters():
    rows = rq.read_disputes()
    clocks = {s["window"]: s for s in rq.read_clocks()}
    assert Counter(n for n, *_ in rows) == {159: 1255, 161: 3773}
    assert Counter(clocks[w]["meter"] for _, w, *_ in rows) == {4: 4894, 3: 134}
    assert len({w for _, w, *_ in rows}) == 602
    assert len({(clocks[w]["source_sha256"], clocks[w]["guides"][i])
                for _, w, i, *_ in rows}) == 5028
    assert sum(len(items) for *_, items in rows) == 7267
    assert Counter(o[2] for *_, items in rows for o in items) == {
        "no_verified_rise": 2937, "low_drum_energy": 4316, "boundary": 14}


def test_repeated_phase_does_not_assign_a_frame_and_unverified_rises_do_not_count():
    links = defaultdict(Counter, {1: Counter(local=3, continuous=1)})
    hits = {"rise": {4: {"frame": 42, "corroborating_frames": [39, 43]}}}
    failed = {4: {"passed": False, "bounds": [38, 45]}}
    p = rq._position(4, 40, hits, links, failed)
    assert p["status"] == "unobserved" and not p["offsets"]
    q = rq.summarize([[159, "w", 4, "none", []]], {("w", 4): p})
    assert q["counts"][159]["relative_only"] == 1
    assert q["advisory_only"]


def test_range_uses_all_measurements_including_signed_offsets():
    hits = {"stereo": {0: {"frame": 80, "corroborating_frames": [78, 82]}},
            "rise": {0: {"frame": 88, "corroborating_frames": [85, 88]}}}
    links = defaultdict(Counter)
    rises = {0: {"passed": True, "bounds": [85, 90]}}
    proof = rq._position(0, 84, hits, links, rises)
    assert proof["span_samples"] == 12 and proof["status"] == "agree"
    assert proof["offsets"] == {"stereo": [-4, -6, -2], "rise": [4, 1, 6]}
    rises[0]["bounds"][1] += 1
    assert rq._position(0, 84, hits, links, rises)["status"] == "competing"
    rises[0]["bounds"][1] += 7
    with pytest.raises(ValueError, match="range"):
        rq._position(0, 84, hits, links, rises)


@pytest.mark.parametrize("meter", [3, 4])
def test_silent_real_measurements_and_checked_roundtrip(tmp_path, meter):
    g = (np.arange(4*meter)*6000 + 24000).tolist()
    signal = np.zeros((g[-1]+24000, 2), np.float32)
    slots = [0, 4, 8]
    item = dict(window="w", source_pcm=rq._pcm_digest(signal), guides=g, lo=0, meter=meter)
    report = rq.inspect_stereo(item, slots, signal)
    assert all(v["status"] == "unobserved" for v in report["observations"])
    packet = dict(key="a", report=report, digest=rq._digest(rq._dump(["a", report])))
    path = tmp_path/"w.json.gz"
    path.write_bytes(gzip.compress(rq._dump(packet)))
    assert rq._load(path, "a", "w", slots)["advisory_only"]
    for key, selected in (("b", slots), ("a", [4])):
        with pytest.raises(ValueError, match="Stale"):
            rq._load(path, key, "w", selected)
    packet["report"]["observations"][0]["offsets"]["stereo"] = [0, 0, 0]
    path.write_bytes(gzip.compress(rq._dump(packet)))
    with pytest.raises(ValueError, match="Stale"):
        rq._load(path, "a", "w", slots)
    signal[0, 1] = 1.
    with pytest.raises(ValueError, match="samples"):
        rq.inspect_stereo(item, slots, signal)
