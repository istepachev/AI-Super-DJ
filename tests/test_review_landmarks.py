"""Native pulse timing and the ability to transport pulses are distinct."""
import numpy as np
import pytest

from superdj.review_stretch import check_observed_spacing, landmark_conflicts, render_landmarks


def test_adjacent_early_and_late_drum_from_archive():
    rows = [dict(slot=i, frame=None) for i in range(16)]
    rows[13]["frame"] = 8594652
    rows[14]["frame"] = 8598226
    result = check_observed_spacing(rows, np.arange(16)*8392, 48000)
    assert result["measured"] == 2
    assert not result["audio_checked"]
    assert result["conflicts"] == [
        dict(left_slot=13, right_slot=14, source_samples=3574, target_samples=8392, reason="extension")]
    rows[14]["clipped"] = True
    assert not check_observed_spacing(rows, np.arange(16)*8392, 48000)["conflicts"]
    rows[14]["slot"] = 0
    with pytest.raises(ValueError):
        check_observed_spacing(rows, np.arange(16)*8392, 48000)


def test_no_late_failure_for_spacing_that_could_be_rejected_before_loading():
    points = [[0, 0], [5000, 5000], [9000, 12401], [11999, 18600], [21000, 21700]]
    errors = landmark_conflicts(points, 48000)
    assert [v["reason"] for v in errors] == ["extension", "extension", "compression"]
    silent = np.zeros((21000, 2), dtype="float32")
    with pytest.raises(ValueError, match="Unsafe interval"):
        render_landmarks(silent, points, 48000)
    assert len(landmark_conflicts(points, 48000, allow_sustain=True)) == 2
    assert not landmark_conflicts([[0, 0], [4000, 7400]], 48000)
    assert landmark_conflicts([[0, 0], [2879, 4000]], 48000)[0]["reason"] == "protected_interval"


@pytest.mark.parametrize("bad", [[[-1, 0], [0, 5000]], [[0, 0], [5000., 6000]], [0, 42]])
def test_bad_landmark_data(bad):
    with pytest.raises(ValueError):
        landmark_conflicts(bad, 48000)

def test_inspection_reads_only_possible_sustained_centres_on_absolute_clock():
    starts = [13000, 16460, 22000, 25460, 28920]
    targets = np.array([0, 6580, 12120, 18700, 26700])
    rows = [dict(slot=i, frame=v) for i, v in enumerate(starts)]
    reads = []

    def read(first, end):
        reads.append((first, end))
        if first == starts[0]:
            return .07*np.cos(2*np.pi*np.arange(end-first)[:, None]/240+np.array([.0, .3]))
        return np.zeros((end-first, 2))

    info = check_observed_spacing(rows, targets, 48000, read_interval=read)
    assert info["audio_checked"] and reads == [(13000, 16460), (22000, 25460)]
    assert [r["status"] for r in info["sustain_checks"]] == ["supported", "unsupported"]
    assert [r["left_slot"] for r in info["conflicts"]] == [0, 2, 3]
    assert [r["left_slot"] for r in info["remaining_conflicts"]] == [2, 3]
    with pytest.raises(ValueError, match="Invalid source interval"):
        check_observed_spacing(rows, targets, 48000, read_interval=lambda i, j: read(i, j)[:-1])


@pytest.mark.parametrize("rate", [44100, 48000, 96000])
def test_close_group_copies_both_attacks_and_outer_guards(rate):
    from superdj.review_stretch import preflight_sustains, verify_landmarks

    samples = np.random.default_rng(rate).normal(0, .13, (rate, 2)).astype("f4")
    early, moved = rate//4, rate//4+rate//80
    gap = round(rate*.0282)
    guard = round(rate*.018)
    points = [(0, 0), (early, moved), (early+gap, moved+gap), (rate, rate)]
    assert landmark_conflicts(points, rate)[0]["reason"] == "protected_interval"
    with pytest.raises(ValueError):
        render_landmarks(samples, points, rate)
    options = dict(rigid_intervals=(1,))
    assert not landmark_conflicts(points, rate, **options)
    assert not preflight_sustains(samples, points, rate, **options)
    result, _ = render_landmarks(samples, points, rate, **options)
    assert np.array_equal(result[moved-guard:moved+gap+guard],
                          samples[early-guard:early+gap+guard])
    assert verify_landmarks(samples, result, points[1:3], rate) == [moved, moved+gap]


@pytest.mark.parametrize("i", [0, -1, 2, 3, 1.0, True, np.bool_(True)])
def test_rigid_mark_requires_two_interior_points(i):
    with pytest.raises(ValueError):
        landmark_conflicts([(0, 0), (8000, 8000), (9000, 9000), (20000, 20000)],
                           48000, rigid_intervals=[i])


@pytest.mark.parametrize("ds,dt", [(0, 0), (-1, -1), (1234, 1233), (1233, 1234)])
def test_rigid_group_does_not_allow_motion_or_reversal(ds, dt):
    with pytest.raises(ValueError):
        landmark_conflicts([(0, 0), (8000, 8000), (8000+ds, 8000+dt), (20000, 20000)],
                           48000, rigid_intervals=[1])


def test_guard_still_applies_outside_rigid_pair():
    points = [(0, 0), (1100, 1200), (1900, 2000), (3700, 3600)]
    assert [t["left"] for t in landmark_conflicts(points, 48000, rigid_intervals=[1])] == [0, 2]
