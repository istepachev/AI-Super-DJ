from types import SimpleNamespace
import unittest
from exclusive_stage_meter_v3 import ExclusiveStageMeter


class TimerTest(unittest.TestCase):
    def test_scoped_calls_preserve_result_and_failure(self):
        m=ExclusiveStageMeter();obj=SimpleNamespace(inner=lambda n:n*2)
        def outer(n):return obj.inner(n)+1
        obj.outer=outer;original=obj.inner
        with m.install([(obj,'inner','inner'),(obj,'outer','outer')]):
            self.assertEqual(obj.outer(3),7)
            with self.assertRaises(TypeError):obj.outer(None)
        self.assertIs(obj.inner,original);self.assertIs(obj.outer,outer)
        s=m.snapshot()['stages'];self.assertEqual(s['inner']['calls'],2);self.assertEqual(s['outer']['failures'],1)
        self.assertAlmostEqual(s['outer']['inclusive_seconds'],s['outer']['exclusive_seconds']+s['inner']['inclusive_seconds'],places=9)


if __name__=='__main__':unittest.main()
