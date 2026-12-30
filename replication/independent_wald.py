"""Independent check of both HAC Wald restrictions, resulting p-values and the levels restriction."""
from models import *
import statsmodels.api as sm
vals=[]
for n in s.drop('food_symmetric').index:
 for sr in [True,False]:
  r,i=design(n,sr)
  z=sm.OLS(r.y,r.X).fit(cov_type='HAC',cov_kwds={'maxlags':r.hac_lags,'use_correction':True})
  t=pd.read_csv(out/(n+('_sr' if sr else '_ecm')+'_asymmetry.csv')).iloc[0]
  for test in (['SR_sum','SR_impact'] if sr else ['SR_sum','SR_impact','LR']):
   c=np.zeros(len(r.names))
   for j,nm in enumerate(r.names):
    if '_pos.' not in nm and '_neg.' not in nm:continue
    if test=='LR' and nm.startswith('D.'):continue
    if test!='LR' and not nm.startswith('D.'):continue
    if test=='SR_impact' and not nm.endswith('.L0'):continue
    c[j]=1 if '_pos.' in nm else -1
   w=z.f_test(c)
   vals.append([n,'SR' if sr else 'UECM',test,float(w.fvalue),float(w.pvalue),abs(w.fvalue-t[test+'_F']),abs(w.pvalue-t[test+'_p'])])
df=pd.DataFrame(vals,columns=['spec','model','restriction','F','p','abs_F_error','abs_p_error'])
df.to_csv(ck/'wald_crosscheck.csv',index=False)
print(df.iloc[:5],df.abs_F_error.max(),df.abs_p_error.max())
assert df.abs_p_error.max()<1e-7
