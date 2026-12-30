"""Repeat component screens over the 200 contiguous common months preceding dynamic lag loss."""
from models import *
v={}
for name in ['food','food_usd_eop','food_thr_0.2pct']:
 L,meta=a.build_levels(raw,a.resolve_spec(name,a.CONFIG))
 assert len(L)==200
 for sign,col in zip(['pos','neg'],meta['asym_cols']):v[name+'_'+sign]=L[col]
u,z,_=a.run_unit_roots(v,a.CONFIG)
u.to_csv(ck/'partial_common.csv')
z.to_csv(ck/'partial_common_ZA.csv',index=False)
