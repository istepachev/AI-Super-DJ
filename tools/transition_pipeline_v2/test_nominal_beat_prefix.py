import unittest
import numpy as np
from superdj import render
from nominal_beat_prefix import BeatPrefix,BeatPrefixes,proof_for_exact_candidate,REASON


class NominalBeatTests(unittest.TestCase):
    def setUp(self):
        intervals=np.full(160,.5);intervals[[17,76,94]]=[.37,.62,.7]
        self.beats=np.r_[0.,np.cumsum(intervals)];self.record=dict(id='R',bpm=120,beats=self.beats.tolist(),downbeats=self.beats[::4].tolist(),duration=float(self.beats[-1]),grid={'meter':4},grid_status='reviewed',grid_confidence=1.,meter=4)
        self.grid=render._grid(self.record,.75);self.prefix=BeatPrefix(self.beats,120,.15)

    def original_timing_refuses(self,cue,role,beats):
        try:render._select_window(self.record,self.grid,locked_cue_seconds=cue,beat_count=beats,region=role,count=beats/4,target_bpm=120,sample_rate=48000,max_trim_seconds=100.,max_local_warp_change=.15,minimum_grid_confidence=.75)
        except render.RenderError as e:return str(e)==REASON
        return False

    def test_matches_original_every_cue_within_test_types(self):
        for role in ('head','tail'):
            for n in (8,16,32,64,128,176):
                for cue in list(self.beats[::4])+[float(x)+2e-5 for x in self.beats[::7]]+[.121,-1,100.]:
                    proof=self.prefix.check(cue=cue,region=role,beat_count=n,sample_rate=48000,duration=self.record['duration'],max_trim_seconds=100.)
                    self.assertEqual(bool(proof and proof['state']=='REJECT'),self.original_timing_refuses(cue,role,n),(cue,role,n,proof))

    def test_changed_grid_creates_new_index(self):
        pool=BeatPrefixes(render);self.assertTrue(pool.enabled)
        first=pool.get(self.record,.15);self.assertIs(first,pool.get(self.record,.15))
        edited={**self.record,'beats':self.beats.copy()};edited['beats'][4]+=.01
        self.assertNotEqual(first.binding,pool.get(edited,.15).binding)

    def test_skips_only_explicit_non_loop_sync_candidate(self):
        pool=BeatPrefixes(render);a=self.record;b={**self.record,'id':'B'}
        edge={'transition_policy':'sync','overlap_beats':8,'cue_locks':{'incoming_start_seconds':float(self.beats[16]),'outgoing_end_seconds':float(self.beats[150])}}
        proof=proof_for_exact_candidate(pool,[a,b],('R','B'),edge,{'sample_rate':48000})
        self.assertEqual(proof['state'],'REJECT');self.assertEqual(proof['source_id'],'B')
        self.assertIsNone(proof_for_exact_candidate(pool,[a,b],('R','B'),{**edge,'transition_policy':'native_switch'},{'sample_rate':48000}))
        self.assertIsNone(proof_for_exact_candidate(pool,[a,b],('R','B'),edge,{'allow_hard_cut':True}))

if __name__=='__main__':unittest.main()
