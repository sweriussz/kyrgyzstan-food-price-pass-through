from models import *
from replicate import diagnostics as corrected
import statsmodels.api as sm
from statsmodels.stats import diagnostic as dg
from statsmodels.stats.stattools import jarque_bera
from scipy.stats import kstwo
rows=[];resids=[];diffs=[];tot=[]
for n in s.index:
 for sr in [False,True]:
  typ='SR' if sr else 'UECM'
  r,i=design(n,sr)
  y,X=r.y,r.X
  z=sm.OLS(y,X).fit()
  h=z.get_robustcov_results(cov_type='HAC',maxlags=r.hac_lags,use_correction=True)
  src=pd.read_csv(out/(n+('_sr' if sr else '_ecm')+'_coefficients.csv'),index_col=0)
  assert list(src.index)==r.names
  np.testing.assert_allclose(src.coef,r.beta,atol=1e-12)
  np.testing.assert_allclose(src.se_HAC,r.bse,atol=1e-12)
  diag=corrected(r,a.CONFIG,i)
  vals=dict(BG=dg.acorr_breusch_godfrey(z,nlags=12)[1],BG_sel=dg.acorr_breusch_godfrey(z,nlags=6)[1],
     ARCH=dg.het_arch(z.resid,nlags=6)[1],BP=dg.het_breuschpagan(z.resid,X,robust=True)[1],
     JB=jarque_bera(z.resid)[1],RESET=float(dg.linear_reset(z,power=3,use_f=True).pvalue))
  err={k:abs(v-diag[k][1]) for k,v in vals.items()}
  inf=z.get_influence()
  good=inf.hat_matrix_diag<1-1e-9
  student=np.full(len(y),np.nan)
  student[good]=inf.resid_studentized_internal[good]
  sel=abs(student)>3
  for j,date in enumerate(r.index):
   resids.append([n,typ,date,z.resid[j],inf.hat_matrix_diag[j],student[j],bool(sel[j]) if good[j] else None])
  cu=diag['cusum']
  # Independent minimum-norm least squares on the raw prefixes (no normal equations)
  w=[]
  for t in range(r.k,r.nobs):
   g=X[t]@np.linalg.pinv(X[:t])
   w.append((y[t]-g@y[:t])/np.sqrt(1+g@g))
  w=np.array(w);m=len(w);t=np.arange(1,m+1)
  C=w.cumsum()/np.sqrt(w@w/m);S=(w*w).cumsum()/(w@w)
  cross=bool(np.any(abs(C)>.948*np.sqrt(m)*(1+2*t/m)))
  sq=bool(np.any(abs(S-t/m)>kstwo.isf(.05,max(int(m/2-1),2))))
  assert (cross,sq)==(cu['cusum_out'],cu['cusumsq_out'])
  diffs.append(dict(spec=n,model=typ,coef=max(abs(z.params-r.beta)),HAC=max(abs(h.bse-r.bse)),**err,
     CUSUM=max(abs(C-cu['cusum'])),CUSUMSQ=max(abs(S-cu['cusumsq'])),outlier_dates_match=list(diag['outliers'].index)==list(r.index[sel])))
  rows.append(dict(spec=n,model=typ,n=r.nobs,K=r.k,initial_rank=np.linalg.matrix_rank(X[:r.k]),first=r.index[0],last=r.index[-1],
   **{k:vals[key] for k,key in zip(['BG12_p','BG6_p','ARCH6_p','BP_p','JB_p','RESET_p'],vals)},
   CUSUM_out=cross,CUSUMSQ_out=sq,Pearson_K=jarque_bera(z.resid)[3],excess=jarque_bera(z.resid)[3]-3,outliers=sel.sum(),unit_leverage=(~good).sum()))
D=pd.DataFrame(rows);E=pd.DataFrame(diffs)
D.to_csv(ck/'diagnostics.csv',index=False);E.to_csv(ck/'independent_errors.csv',index=False)
R=pd.DataFrame(resids,columns=['spec','model','date','residual','leverage','studentized','outlier'])
R.to_csv(ck/'residuals.csv',index=False)
R[R.outlier.eq(True)].to_csv(ck/'outliers.csv',index=False)
print(E.iloc[:,2:-1].max(),E.outlier_dates_match.all())
print(D.iloc[[0,1,8,9]].to_string())
for typ,b in D.groupby('model'):
 tot.append(dict(model=typ,**{k:int((b[k]<.05).sum()) if k.endswith('_p') else int(b[k].sum()) for k in b.columns if k.endswith(('_p','_out'))}))
print(tot)
pd.DataFrame(tot).to_csv(ck/'counts.csv',index=False)
assert E.iloc[:,2:-1].max().max()<1e-6 and E.outlier_dates_match.all()
