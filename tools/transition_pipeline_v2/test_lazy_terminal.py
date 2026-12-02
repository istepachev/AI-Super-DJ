from types import SimpleNamespace
import unittest
from lazy_terminal import ensure_ready,TerminalRefreshNeeded


class Book:
    def __init__(self,context,complete=True,accepted=None):self.state=dict(accepted=accepted,terminal_precheck_context=context);self.complete=complete
    def terminal_permitted(self):return self.complete

class LazyTests(unittest.TestCase):
    def setUp(self):
        self.books={('B','C'):Book('old'),('D','E'):Book('stale')};self.calls=[];self.auth={}
        edges=[dict(**{'from':a,'to':b},finite_terminal_switch=True,native_switch_authority_sha256=a+b)for a,b in self.books]
        self.search=SimpleNamespace(current_plan={'edges':edges},current_rows=[],current_files={},full_controls={},_book=lambda p:self.books[p],index=SimpleNamespace(session=SimpleNamespace(digest=lambda p:p)))
    def key(self,*args):pair=args[3];self.calls.append(pair);return 'current'
    def call(self,identity=None,pair=None):return ensure_ready(self.search,identity=identity,pair=pair,key_function=self.key,authorize=self.auth.__setitem__)
    def test_earlier_source_does_not_refresh_future_pair(self):
        for _ in range(20):self.call('A')
        self.assertEqual(self.calls,[]);self.assertEqual(self.auth,{})
    def test_stale_terminal_cannot_authorize(self):
        with self.assertRaises(TerminalRefreshNeeded)as exc:self.call('B')
        self.assertEqual(exc.exception.pair,('B','C'));self.assertEqual(self.auth,{})
    def test_current_complete_terminal_can_authorize_at_frontier(self):
        self.books['B','C'].state['terminal_precheck_context']='current';self.call('B');self.assertEqual(self.auth,{('B','C'):'BC'})
        self.assertEqual(self.calls,[('B','C')]);self.assertNotIn(('D','E'),self.auth)
    def test_incomplete_ladder_never_authorized_even_same_context(self):
        self.books['B','C'].state['terminal_precheck_context']='current';self.books['B','C'].complete=False
        with self.assertRaises(TerminalRefreshNeeded):self.call(pair=('B','C'))
        self.assertEqual(self.auth,{})
    def test_existing_accepted_preserved(self):
        self.books['B','C'].state['accepted']={'verified':True};self.call('C');self.assertEqual(self.auth,{('B','C'):'BC'});self.assertEqual(self.calls,[])

if __name__=='__main__':unittest.main()
