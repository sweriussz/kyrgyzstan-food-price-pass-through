"""Run the supplied script with two reporting corrections. No estimation or selection changes."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ.setdefault("MPLBACKEND","Agg")
import numpy as np,pandas as pd
from scipy.stats import f
import nardl_analysis_audited as a
from pathlib import Path
import sys,subprocess

def reset(res,powers=(2,3)):
    fit=res.fitted/np.std(res.fitted)
    X=np.column_stack([res.X]+[fit**p for p in powers])
    b,_,k,_=np.linalg.lstsq(X,res.y,rcond=None)
    assert k==X.shape[1]
    e=res.y-X@b
    df=len(e)-k
    q=len(powers)
    F=(res.rss/(e@e)-1)*df/q
    return F,f.sf(F,q,df)

def diagnostics(res,cfg,info):
    ok=1-res.leverage>1e-9
    v=res.resid[ok]/np.sqrt(res.sigma2*(1-res.leverage[ok]))
    big=pd.Series(v,index=res.index[ok])
    if not ok.all():print("Undefined studentized residuals (unit leverage):",', '.join(res.index[~ok].strftime('%Y-%m')))
    return dict(BG=a.breusch_godfrey(res,cfg['BG_LAGS_REPORT']),BG_sel=a.breusch_godfrey(res,cfg['BG_LAGS_SELECT']),
        ARCH=a.arch_lm(res.resid,6),BP=a.breusch_pagan_koenker(res),JB=a.jarque_bera(res.resid),
        RESET=reset(res),cusum=a.cusum_tests(res),outliers=big[big.abs()>3])
if __name__=='__main__':
    Path('checks').mkdir(exist_ok=True)
    a.diagnostics=diagnostics
    results=a.main()
    assert list(results)==list(a.SPECS)
    if '--models-only' not in sys.argv:
        for script in ['roots','sensitivity','diagnostics','bounds','make_figures','compare']:
            subprocess.run([sys.executable,script+'.py'],check=True)
