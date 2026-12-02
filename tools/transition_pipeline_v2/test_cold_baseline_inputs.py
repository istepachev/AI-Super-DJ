import unittest
from unittest.mock import patch,Mock
from collections import OrderedDict
from pathlib import Path
import cold_baseline_inputs as c


class ColdContractTests(unittest.TestCase):
    def setUp(self):
        self.old_plan,self.old_media,self.old_hot=c._plan,c._media,c._hot
        ids=[f'track_{n}'for n in range(7)];self.files={str(Path('test-cold-fixture')/i/'path.wav'):dict(source_id=i,role='path',sha256=str(n)*64)for n,i in enumerate(ids)}
        c._plan=dict(max_hot_sources=5,order=ids,files=self.files);c._media=object();c._hot=OrderedDict((i,None)for i in ids[:5]);self.session=Mock()
    def tearDown(self):c._plan,c._media,c._hot=self.old_plan,self.old_media,self.old_hot
    def test_only_oldest_cold_source_can_leave_hot_set(self):
        with patch.object(Path,'is_file',return_value=True),patch.object(c,'archive_one')as archive:
            c.before_id('track_5',self.session)
            self.assertEqual(list(c._hot),[f'track_{i}'for i in range(1,6)])
            archive.assert_called_once_with(Path(next(iter(self.files))),c._media)
            self.session.release_workers.assert_called_once()
    def test_repeated_use_does_not_archive_an_active_source(self):
        with patch.object(c,'archive_one')as archive:
            c.before_id('track_1',self.session);c.before_id('track_1',self.session)
            archive.assert_not_called();self.assertEqual(list(c._hot)[-1],'track_1')
    def test_unlisted_path_not_managed(self):
        self.assertTrue(c.managed(next(iter(self.files))));self.assertFalse(c.managed('different-fixture/source.wav'))
    def test_wrong_archive_cannot_replace_prepared_audio(self):
        p=next(iter(self.files));row=dict(codec='wavpack_exact_wave_v1',verified_full_original_bytes=True,sha256='f'*64,archive=str(c.V/'result_archives'/'a.wv'))
        self.assertFalse(c.valid_row(p,row))

if __name__=='__main__':unittest.main()
