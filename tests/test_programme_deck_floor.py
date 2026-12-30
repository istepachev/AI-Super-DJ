"""An automatic pool remains usable when a reserve exceeds the working limit."""
from types import SimpleNamespace
import pytest

from superdj import programme, resources
from superdj.storage_budget import StorageLimitError

REQUEST = programme.ProgrammeRequest(420, reserve_count=1)
LIMIT = 7_000_000_000


def sources(tmp_path):
    files = []
    for i, size in enumerate((55, 45, 37, 32, 23, 12)):
        f = tmp_path / f"artist {i} - song {i}.flac"
        f.write_bytes(bytes([i]) * size)
        files.append(f.resolve())
    return files


def test_new_pool_preserves_ordinary_sources_and_unselected_probes(tmp_path):
    paths = sources(tmp_path)
    log = []
    def probe(path):
        log.append(path)
        return (5296.32 if path == paths[0] else 341., 44100)
    def digest(p):
        assert p != paths[0]
        return p.name
    record = programme.select_pool(paths, REQUEST, allow_repeats=True,
        probe=probe, fingerprint=digest, rolling_limit_bytes=LIMIT)
    assert log == paths[:4]
    plan = record["programme"]
    assert [t["path"] for t in record["tracks"]] == list(map(str, paths[1:4]))
    assert plan["remaining_paths"] == list(map(str, paths[4:] + paths[:1]))
    assert plan["remaining_probes"] == {str(paths[0]): [5296.32, 44100]}
    assert plan["reserve_ids"] == ["track_03"]
    assert not plan["excluded_metadata_sources"]
    # Preserve the non-rolling path and leave existing manifests alone.
    original = programme.select_pool(paths, REQUEST, allow_repeats=True,
        probe=probe, fingerprint=lambda p:p.name)
    assert str(paths[0]) in [t["path"] for t in original["tracks"]]


def test_deferred_reserve_is_bounded_and_can_be_reconsidered(tmp_path):
    paths = sources(tmp_path)
    log = []
    def probe(path):
        log.append(path)
        return (5296.32 if path == paths[3] else 350., 44100)
    options = dict(probe=probe, fingerprint=lambda p:p.name)
    record = programme.select_pool(paths[:5], REQUEST, allow_repeats=True,
                                   rolling_limit_bytes=LIMIT, **options)
    meta = record["programme"]
    tracks = list(record["tracks"])
    added = programme.expand_reserve_batch(record, tracks, REQUEST,
        rolling_limit_bytes=LIMIT, **options)
    assert len(added) == 1 and added[0]["path"] == str(paths[4])
    assert meta["remaining_paths"] == [str(paths[3])]
    for _ in range(2):
        assert programme.expand_reserve_batch(record, list(record["tracks"]), REQUEST,
            rolling_limit_bytes=LIMIT, **options) == []
    assert not meta["excluded_metadata_sources"]
    again = programme.expand_reserve_batch(record, list(record["tracks"]), REQUEST,
        rolling_limit_bytes=64_000_000_000, **options)
    assert [t["path"] for t in again] == [str(paths[3])]
    assert log == paths[:5]
    assert not meta["remaining_paths"] and not meta["remaining_probes"]


def test_shortage_is_a_service_error_and_estimate_is_strict(tmp_path):
    paths = sources(tmp_path)
    with pytest.raises(StorageLimitError):
        programme.select_pool(paths, REQUEST, allow_repeats=True,
            probe=lambda _:(5296., 44100), rolling_limit_bytes=LIMIT)
    assert resources.rolling_deck_floor(10., 22050) == 14 * 10 * 44100 * 8
    bound = resources.rolling_deck_floor(350., 96000)
    assert not programme._defer_source(350., 96000, bound)
    assert programme._defer_source(350., 96000, bound-1)
    assert programme.rolling_pool_options(SimpleNamespace(rolling_storage=False)) == {}
    for value in (0., -1., float("nan")):
        with pytest.raises(ValueError):
            resources.rolling_deck_floor(value, 44100)
