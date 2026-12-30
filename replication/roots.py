"""Original screens plus both signed components on each complete exchange-rate history."""
import pandas as pd, numpy as np
import nardl_analysis_audited as a
cfg=a.CONFIG
raw=a.load_data(cfg)
v={}
for name in a.SPECS:
 s=a.resolve_spec(name,cfg)
 for col in [s['dep']]+s['asym']+s['linear']:
  v[a.feature_name(col)]=a.feature_series(raw,col).dropna()
assert len(v)==15
for name in ['food','food_usd_eop','food_thr_0.2pct']:
 s=a.resolve_spec(name,cfg)
 x=a.feature_series(raw,s['asym'][0])
 z=a.partial_sums(x,s['asym_threshold'])
 if not s['asym_threshold']:np.testing.assert_allclose(z[0]+z[1],x-x.iloc[0],atol=1e-12)
 for sign,y in zip(['pos','neg'],z):v[name+'_'+sign]=y
tab,za,_=a.run_unit_roots(dict(list(v.items())[15:]),cfg)
tab.to_csv('checks/partial_sums.csv')
za.to_csv('checks/partial_ZA.csv',index=False)
rows=[]
for name,s in v.items():
 for form,t in [('level',s),('diff',s.diff().dropna())]:
  extra=a.seasonal_dummies(t.index).values
  def record(test,model,r):
   rows.append([name,form,test,model,len(t),r['stat'],r['cv'][.05],r['reject5'],r.get('lags'),t.index[r['break_pos']].strftime('%Y-%m') if test=='ZA' else ''])
  for m in (['c','ct'] if form=='level' else ['c']):
   for ic in ['aic','bic']:record('ADF_'+ic,m,a.adf_test(t.values,m,ic=ic,extra=extra))
   record('KPSS',m,a.kpss_test(t.values,m))
  for m in ['c','both']:record('ZA',m,a.zivot_andrews(t.values,m,cfg['ZA_TRIM'],extra=extra))
pd.DataFrame(rows,columns=['series','form','test','model','n','stat','cv5','reject','lags','break']).to_csv('checks/roots_full.csv',index=False)
