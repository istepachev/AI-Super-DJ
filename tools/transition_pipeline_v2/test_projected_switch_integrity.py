import copy,hashlib,json,unittest
from types import SimpleNamespace
from projected_switch_integrity import rebind_projection,reopen_service_only,SERVICE_REASON

def cut(a,b,e):return hashlib.sha256(json.dumps([a,b,e['cue_locks']],sort_keys=True).encode()).hexdigest()

class IntegrityTest(unittest.TestCase):
    def setUp(self):
        edge={'from':'a','to':'b','transition_policy':'native_switch','finite_terminal_switch':True,'cue_locks':{'outgoing_end_seconds':20,'incoming_start_seconds':5}}
        edge['native_switch_authority_sha256']=cut('a','b',edge)
        self.p={'edges':[edge]};self.q=copy.deepcopy(self.p);self.q['edges'][0]['cue_locks']['outgoing_end_seconds']=24
        self.events=[];self.book=SimpleNamespace(state={'accepted':None,'active':None,'steps':{'1':{'disposition':'precheck_skipped','audio_attempts':0,'evidence':{'kind':'exact_geometry','reason':SERVICE_REASON}},'2':{'disposition':'mix_refused','audio_attempts':1},'3':{'disposition':'precheck_skipped','audio_attempts':0,'evidence':{'kind':'exact_geometry','reason':'real timing bound'}}}},event=lambda *a,**k:self.events.append((a,k)))
        self.search=SimpleNamespace(_book=lambda pair:self.book,note=lambda *a,**k:self.events.append((a,k)))
    def test_projected_only(self):
        rebind_projection(self.search,self.p,self.q,cut)
        self.assertEqual(self.q['edges'][0]['native_switch_authority_sha256'],cut('a','b',self.q['edges'][0]));self.assertEqual(self.p['edges'][0]['cue_locks']['outgoing_end_seconds'],20)
        self.assertTrue(self.events[0][1]['terminal_proof_not_updated'])
    def test_accepted_native_cut_not_modified(self):
        self.book.state['accepted']={'rank':2}
        with self.assertRaisesRegex(ValueError,'accepted native switch'):rebind_projection(self.search,self.p,self.q,cut)
    def test_only_service_metadata_reopened(self):
        self.assertEqual(reopen_service_only(self.book),[1]);self.assertEqual(set(self.book.state['steps']),{'2','3'});self.assertFalse(self.events[0][1]['physical_attempts_reset']);self.assertEqual(reopen_service_only(self.book),[])
    def test_active_and_accepted_not_reset(self):
        for name in ('active','accepted'):
            self.book.state[name]={'rank':2};self.assertEqual(reopen_service_only(self.book),[]);self.assertIn('1',self.book.state['steps']);self.book.state[name]=None

if __name__=='__main__':unittest.main()
