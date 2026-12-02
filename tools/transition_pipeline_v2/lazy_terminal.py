"""Fail-closed, local-frontier terminal proof refresh.

A selected terminal plan is *metadata only* until its current context has
passed the original exact ledger checks at the first incident native producer.
No acoustic or ownership gate is replaced. The render boundary independently
requires the validated authorization; UNKNOWN cannot produce a cut.
"""

class TerminalRefreshNeeded(Exception):
    def __init__(self,pair,context,previous):
        super().__init__('Terminal context must be refreshed before real clip: '+str(pair))
        self.pair=tuple(pair);self.context=context;self.previous=previous


def ensure_ready(search,*,identity=None,pair=None,key_function=None,authorize=None):
    """Call before native cache lookup/producer or overlap work.

    key_function checks the original full context, including current prepared
    identities. Returning only after all incident terminal edges are valid
    prevents the renderer from consuming a stale zero-overlap authority.
    """
    if key_function is None:
        from source_context import terminal_key as key_function
    plan=search.current_plan;rows=search.current_rows;files=search.current_files;controls=search.full_controls
    if plan is None:raise RuntimeError('Native producer has no current programme')
    for edge in plan['edges']:
        if not edge.get('finite_terminal_switch')or edge.get('finite_placeholder'):continue
        target=(edge['from'],edge['to'])
        if identity not in target and pair!=target:continue
        book=search._book(target)
        if book.state['accepted']is None:
            context=key_function(plan,rows,files,target,controls,search.index.session.digest)
            prior=book.state.get('terminal_precheck_context')
            if not book.terminal_permitted()or context!=prior:raise TerminalRefreshNeeded(target,context,prior)
        if authorize is not None:authorize(target,edge['native_switch_authority_sha256'])
