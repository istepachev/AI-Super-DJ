import unittest
from dataclasses import asdict
from resume_verified_v3 import choose, InvalidCheckpoint


class RouteTest(unittest.TestCase):
    def pick(self,**kwargs):
        flags=dict(has_result=False,has_premix=False,has_retirement=False,has_assembly=False,has_selected=False,has_preparation=False)
        flags.update(kwargs)
        return choose(**flags).stage
    def test_completed_always_wins(self):
        self.assertEqual(self.pick(has_result=True,has_premix=True,has_preparation=True,has_selected=True),'COMPLETE_VERIFY')
    def test_premix_finishing_only(self):
        self.assertEqual(self.pick(has_premix=True,has_retirement=True,has_selected=True),'FINISH_ONLY')
    def test_missing_premix_never_regenerates_deleted_sources(self):
        with self.assertRaises(InvalidCheckpoint):self.pick(has_retirement=True,has_selected=True)
    def test_assembly_checkpoint(self):self.assertEqual(self.pick(has_assembly=True,has_selected=True),'ASSEMBLY_ONLY')
    def test_pair_search_resume(self):self.assertEqual(self.pick(has_selected=True,has_preparation=True),'CONTINUE_LADDER')
    def test_prepare_and_plan(self):
        self.assertEqual(self.pick(),'PREPARE');self.assertEqual(self.pick(has_preparation=True),'PLAN')


if __name__=='__main__':unittest.main()
