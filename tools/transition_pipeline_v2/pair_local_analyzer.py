"""Only the two records a candidate selector can read are deep-copied.

The stock FastAnalyzer methods access records, sections, bass profiles and
prepared data by candidate pair ID. This wrapper does not cache their answers,
alter any threshold, or hide current neighbouring geometry from the separate
full-program preview. The original analyzer stays the producer of all results.
"""


def create(analyzer,records,profiles,sections,prepared,pair,**kwargs):
    ids=set(pair)
    if len(ids)!=2:raise ValueError('Exactly two distinct sources required')
    chosen=[r for r in records if r['id']in ids]
    if len(chosen)!=2:raise ValueError('Missing or duplicated pair source')
    # The stock optional projected_play_seconds mapping may mention other
    # chapters. Keep all compact chapter caps rather than silently lose them.
    return analyzer(chosen,{k:v for k,v in profiles.items()if k in ids},
        sections,{k:v for k,v in prepared.items()if k in ids},**kwargs)
