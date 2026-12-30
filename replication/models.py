from pathlib import Path
import pandas as pd,numpy as np
import nardl_analysis_audited as a
out=Path(a.CONFIG['OUTPUT_DIR'])
ck=Path('checks')
ck.mkdir(exist_ok=True)
s=pd.read_csv(out/'summary_all_specs.csv',index_col='spec')
assert list(s.index)==list(a.SPECS)
raw=a.load_data(a.CONFIG)
def design(n,sr=False):
 spec=a.resolve_spec(n,a.CONFIG)
 l,m=a.build_levels(raw,spec)
 f=a.build_fixed(l.index,spec,a.CONFIG)
 lag=s.loc[n,('SR_' if sr else '')+'p/qa/ql']
 p,q,r=map(int,lag.replace('-','1').split('/'))
 y,x,i=a.build_design(l,m,f,p,q,r,max(p,q,r),with_levels=not sr)
 res=a.OLS(y,x,hac_lags=spec['hac_lags'])
 assert len(y)==s.loc[n,'SR_n' if sr else 'n']
 return res,i
