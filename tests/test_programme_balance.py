"""Regression cases for early CUE planning before any audio operation."""

from superdj.programme_balance import balanced_proposals
from superdj.programme import _matches_primary_share


def case():
    current = tuple(range(1, 35))
    pool = {k: dict(folder="main" if k<=29 or k==35 else "other",
                    duration_seconds=210. if k<=29 else 170.)
            for k in range(1, 38)}
    request = dict(primary_source_share=dict(percent=85, main_ids=list(range(1,30))+[35]),
                   automatic_selection=True, explicit_count=None, minimum_seconds=6480)
    times = {k: 210. for k in current}
    times.update({30: 118., 33: 99.})
    return current, pool, request, times


def test_both_failed_chapters_replaced_from_the_right_group():
    current, pool, request, times = case()
    choices = list(balanced_proposals(current,pool,[35,36,37],{29},request,times=times))
    assert len(choices[0]) == 34 and 36 in choices[0] and 37 in choices[0]
    assert 33 not in choices[0] and 30 not in choices[0]
    assert all(29 in ids and _matches_primary_share(ids,request) for ids in choices)


def test_first_useful_rounded_smaller_count_not_an_unusable_single_removal():
    current, pool, request, times = case()
    choices = list(balanced_proposals(current,pool,[35,36],{1,29},request,times=times))
    assert any(len(ids)==30 and len(set(ids)&{30,33})==0 for ids in choices)
    for ids in choices:
        assert set(ids)>={1,29} and _matches_primary_share(ids,request)
        assert len(ids)==len(set(ids))
    request['explicit_count']=34
    exact = list(balanced_proposals(current,pool,[35,36],{33},request,times=times))
    assert exact and all(33 in ids and 30 not in ids and len(ids)==34 for ids in exact)


def test_structural_blocks_are_hard_but_pacing_is_contextual():
    current, pool, request, times = case()
    choices = list(balanced_proposals(current,pool,[35,36,37],{2},request,blocked={5,32},past={36:4}))
    assert not {5,32}.intersection(choices[0]) and {35,37}<=set(choices[0])
    assert all(not {5,32}.intersection(ids) for ids in choices)
    request['fixed_order']=list(current)
    assert not list(balanced_proposals(current,pool,[35,36,37],{2},request,times=times))
