"""Preserve signed intervention failures, including marks outside their cell."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

from tools import review_contact_invariance as audit, review_contact_margin as retry


ROOT = Path(__file__).resolve().parents[1]/"tools"


def _bank(label, digest):
    data = gzip.decompress((ROOT/f"pulse-contact-{label}-v1.json.gz").read_bytes())
    assert hashlib.sha256(data).hexdigest() == digest
    return json.loads(data)


def test_late_marker_interventions_are_disjoint_from_shadow_trials():
    records = _bank("interventions", "98156231ad957ea866926ba8ccc9f4462e91f8b1d5ecd26715f901b37fe42d91")
    margins = _bank("margin", "5998a7bead80df2a5c305712498b9674a23a3b0b31fdd4f945c587bed6b4c0e1")
    fixed, remaining, shadow = Counter(), Counter(), Counter()
    pairs = [("archive", 3, 0), ("holdout", 3, 28), ("blind", 2, 43), ("challenge", 1, 45)]
    for rec, window, (name, version, count) in zip(records, margins, pairs, strict=True):
        panel = audit.evidence.read_json(ROOT/f"pulse-separated-{name}-live-v{version}.json.gz")
        first = audit.score(panel, rec)
        second = retry.score(panel, rec, window)
        assert not first["approved"] and not second["approved"]
        assert first["counts"]["baseline"] == count
        assert first["counts"]["rejected"] == 2*count
        assert sum(first["counts"].values()) == len(audit.PROBES)*count
        by = first["interventions"]
        for key, n in (("joint", 2), ("flip", 1), ("swap", 1), ("half", 1)):
            assert by.get(key, {}) == ({"same_sample": count*n} if count else {})
        for key in ("silence", "reverse"):
            assert by.get(key, {}) == ({"rejected": count} if count else {})
            assert second["missed_interventions"].get(key, {}) == by.get(key, {})
        fixed.update(by.get("fixed", {}))
        remaining.update(second["missed_interventions"].get("fixed", {}))
        shadow.update(second["unchanged_trial"])
    assert fixed == dict(same_sample=674, within_250us=6, prior_outside=7, missing=9)
    assert remaining == dict(same_sample=8, prior_outside=7, missing=1)
    assert shadow == dict(empty=11290, outside=1, source_only=5)
