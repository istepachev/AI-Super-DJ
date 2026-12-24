from io import BytesIO
import unittest
from zipfile import ZipFile

import numpy as np
import soundfile as sf

from superdj.djstudio_review import (bass_rise_candidates, drum_layers, measure_review_fronts,
                                    package_review, translate_review_point, wave_view)
from superdj.project_archive import ArchiveProject, load_djs


class TestStudioReview(unittest.TestCase):
    def test_preview_uses_elapsed_time_not_audio_frame_count(self):
        for rate in (44100, 48000, 96000):
            x = np.zeros((rate*9, 2), dtype=np.float32)
            x[rate, 0] = .8
            x[rate*8, 1] = -.7
            before = x.copy()
            view = np.frombuffer(wave_view(x, rate), "<f4").reshape(2, -1, 4)
            self.assertEqual(view.shape[1], (9*44100+255)//256)
            self.assertEqual(view[0, :, 3].argmax(), 44100//256)
            self.assertEqual(view[1, :, 3].argmax(), 8*44100//256)
            np.testing.assert_array_equal(x, before)

    def test_partial_last_window_and_invalid_input(self):
        x = np.zeros((257, 1))
        x[-1] = .75
        v = np.frombuffer(wave_view(x, 44100), "<f4").reshape(2, 2, 4)
        np.testing.assert_array_equal(v[:, -1, 3], [.75, .75])
        with self.assertRaises(ValueError):
            wave_view(x, 0)
        x[2] = np.nan
        with self.assertRaises(ValueError):
            wave_view(x, 48000)

    def test_preview_and_cues_roundtrip_without_pcm_resampling(self):
        rate = 48000
        tracks = [dict(libraryKey=key, cueData={"hotCuePoints": [{}, {}]},
                       beatData=[dict(time=0, nr=0), dict(time=1, nr=2)]) for key in "ab"]
        media = [dict(key=key, sampleRate=rate, duration=1, externalRec={}) for key in "ab"]
        project = ArchiveProject(dict(audio=media, mix=tracks, autoEffects=[{"duration": 2}]), {})
        decks = [np.zeros((rate, 2), np.float32) for _ in "ab"]
        decks[0][8021] = .7
        decks[1][27102] = -.5
        cues = [[("A", 8021)], [("B", 27102)]]
        raw = package_review(project, decks, rate, "Review", cues)
        meta = load_djs(BytesIO(raw)).mixdata
        self.assertEqual(meta["autoEffects"], project.mixdata["autoEffects"])
        self.assertEqual(tracks[0]["libraryKey"], "a")
        with ZipFile(BytesIO(raw)) as z:
            self.assertIsNone(z.testzip())
            for i, record in enumerate(meta["audio"]):
                name = "audioV2/" + record["importLocation"]
                pcm, sr = sf.read(BytesIO(z.read(name)), dtype="float32")
                np.testing.assert_array_equal(pcm, decks[i])
                self.assertEqual(sr, rate)
                bitmap = z.read("meta/" + record["key"] + ".view")
                self.assertEqual(len(bitmap), 173*32)
                cue = meta["mix"][i]["cueData"]["hotCuePoints"][0]
                self.assertEqual(round(cue["time"]*rate), cues[i][0][1])
        with self.assertRaises(ValueError):
            package_review(project, decks, rate, "Review", [[("A", -1)], []])

    def test_bass_rise_does_not_become_a_percussion_attack(self):
        rate = 48000
        x = np.zeros((rate, 2))
        k = rate//2
        t = np.arange(rate//10)/rate
        x[k:k+len(t)] = (.2*np.sin(2*np.pi*82*t)*(1-np.exp(-350*t))*np.exp(-13*t))[:, None]
        r = measure_review_fronts(x, np.roll(x, 576, axis=0), [k], [k], rate)[0]
        self.assertIsNone(r["offset"])
        self.assertAlmostEqual(r["bass"]["rendered"]["offset"] -
                               r["bass"]["native"]["offset"], 576, delta=12)
        self.assertEqual(bass_rise_candidates([r], rate), {})
        repeated = [r.copy() for _ in range(9)]
        repeated[5]["offset"] = 23
        candidates = bass_rise_candidates(repeated, rate)
        self.assertIn(4, candidates)
        self.assertNotIn(5, candidates)

    def test_silence_or_unrelated_percussion_gets_no_match(self):
        rng = np.random.default_rng(200)
        x = np.zeros((24000, 2))
        y = x.copy()
        x[12000:12600] = rng.normal(0, .12, (600, 2))
        y[12480:13080] = rng.normal(0, .12, (600, 2))
        for other in (y, y*0):
            r = measure_review_fronts(x, other, [12000], [12000], 48000)[0]
            self.assertFalse(r["percussion"]["verified"])
            self.assertIsNone(r["offset"])

    def test_click_followed_by_drum_and_unrelated_second_click(self):
        rate, k = 48000, 12000
        x = np.zeros((rate, 2))
        t = np.arange(300)/rate
        x[k:k+120] = (.03*np.sin(2*np.pi*7300*t[:120]))[:, None]
        x[k+250:k+550] = (.35*np.sin(2*np.pi*580*t))[:, None]
        initial = [dict(index=0, source_front=k, target=k, offset=0)]
        other = {0: [dict(source_front=k+250, offset=250, correlation=.99)]}
        result = drum_layers(x, x, initial, other, [k], rate)
        self.assertEqual(result[0]["offset"], 250)
        self.assertEqual(result[0]["original_layer"]["offset"], 0)
        self.assertEqual(initial[0]["offset"], 0)
        self.assertEqual(drum_layers(x, x*0, initial, other, [k], rate), initial)
        other[0][0]["offset"] = -250
        self.assertEqual(drum_layers(x, x, initial, other, [k], rate), initial)

    def test_displaced_attack_and_local_stereo_transport(self):
        rate = 48000
        rng = np.random.default_rng(92)
        x = rng.normal(0, .0002, (rate, 2))
        grid = np.arange(9)*6000
        k = int(grid[4])
        x[k:k+590] += rng.normal(0, .12, (590, 2))
        for lag in (-624, 683):
            y = np.roll(x, lag, axis=0)
            r = measure_review_fronts(x, y, [k], [k], rate)[0]
            self.assertTrue(r["percussion"]["verified"])
            self.assertAlmostEqual(r["offset"], lag, delta=8)
            start, piece, _ = translate_review_point(y, rate, grid, 1, lag)
            self.assertGreater(start, grid[3])
            self.assertLess(start+len(piece), grid[5])
            np.testing.assert_array_equal(piece[k-start-432:k-start+432], x[k-432:k+432])
            np.testing.assert_array_equal(y, np.roll(x, lag, axis=0))
        with self.assertRaises(ValueError):
            translate_review_point(x, rate, grid, 1, 1600)
