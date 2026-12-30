"""Offline validation of every retained stereo offset, including conflicts."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from tools.review_unresolved_quarters import CATALOGUE, RATE, read_disputes, summarize


def test_rebuild_stereo_summary_without_audio():
    path = Path(__file__).parents[1]/"tools"/"pulse-stereo-quarters-v1.json"
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    assert sha256(raw).hexdigest() == "4a18f8f998307785b18ac4bd490b311600a3b0c14f326b8a5ebd79f696f60fc0"
    stored = json.loads(raw)
    assert stored["advisory_only"] is True and stored["catalogue"] == CATALOGUE
    assert stored["pipeline"] == "eeceefa7466d545901ebf79d2795f0c7cdeb15460781c102a36bb7c05584375c"
    original = read_disputes()
    counter = defaultdict(Counter)
    evidence = {}
    for question, entry in zip(original, stored["data"], strict=True):
        group, w, slot = question[:3]
        assert entry[:2] == [w, slot] and (w, slot) not in evidence
        status, offsets, phase = entry[2:]
        assert set(offsets) <= {"stereo", "rise", "motif", "tap", "bass"}
        times = []
        for mark, lo, hi in offsets.values():
            assert all(type(v) is int for v in (mark, lo, hi))
            assert lo <= mark <= hi and (hi-lo)*4000 <= RATE
            times.extend([lo, hi])
        assert all(type(n) is int and n > 0 for n in phase.values())
        if not times:
            expected = "unobserved"
        elif len(offsets) == 1:
            expected = "single"
        else:
            expected = "agree" if (max(times)-min(times))*4000 <= RATE else "competing"
        assert status == expected
        counter[group][expected] += 1
        evidence[w, slot] = dict(status=status, offsets=offsets, repetition=phase)
    assert dict(counter) == {159: {"single": 393, "unobserved": 796, "competing": 42, "agree": 24},
                             161: {"unobserved": 2526, "single": 1093, "competing": 107, "agree": 47}}
    assert json.loads(json.dumps(summarize(original, evidence))) == {
        key: value for key, value in stored.items() if key != "pipeline"}
