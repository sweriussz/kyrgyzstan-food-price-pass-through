"""Conditional, fixed-X recursive wild bootstrap for two different nulls.
Not critical bounds for a random-X system. Observed lag orders held fixed.
"""
from models import *
B=9999
SEED=20261230
def qr(x):return np.linalg.qr(x,mode='reduced')[0]
def rss(y,x):
 e=y-x@np.linalg.lstsq(x,y,rcond=None)[0]
 return e@e
def simulate(r,i):
 y,X=r.y,r.X
 n,K=X.shape
 k=len(i['levels'])
 dy=[r.idx(j) for j in i['dy_lags']]
 rho=r.idx(i['rho'])
 lv=[r.idx(x+'.L1') for x in i['levels']]
 static=np.delete(X,[rho]+lv+dy,axis=1)
 lev=X[:,lv]
 A=X[:,[rho]+dy]
 F0=(rss(y,np.column_stack([static,A[:,1:]]))/r.rss-1)*(n-K)/(k+1)
 Fx=(rss(y,np.column_stack([static,A]))/r.rss-1)*(n-K)/k
 t=r.beta[rho]/r.bse_classic[rho]
 result=dict(n=n,k=k,df=n-K,F=F0,t=t,Fx=Fx,B=B,seed=SEED)
 # Partial out static columns, then all static terms including explanatory levels.
 Q=qr(static);U=qr(np.column_stack([static,lev]))
 def stats(Y,Z):
  # columns: outcome, lagged level of y, then lagged changes
  M=np.concatenate([Y[:,:,None],Z],axis=2)
  def gram(q):
   v=M-q@(q.T@M)
   return v.transpose(0,2,1)@v
  g=gram(U)
  V=np.linalg.inv(g[:,1:,1:])
  b=(V@g[:,1:,0:1])[:,:,0]
  ss=g[:,0,0]-(b*g[:,0,1:]).sum(1)
  h=gram(Q)
  def restricted(j):
   return h[:,0,0]-(h[:,0,j:][:,None,:]@np.linalg.solve(h[:,j:,j:],h[:,j:,0:1]))[:,0,0]
  return (restricted(2)/ss-1)*(n-K)/(k+1),b[:,0]/np.sqrt(ss*V[:,0,0]/(n-K)),(restricted(1)/ss-1)*(n-K)/k
 np.testing.assert_allclose(np.array(stats(y[None,:],A[None,:,:])).ravel(),[F0,t,Fx],atol=2e-7)
 for block in [False,True]:
  # block null retains lagged y, joint null excludes all lagged levels
  keep=[j for j in range(K) if j not in lv and (block or j!=rho)]
  b=np.zeros(K);b[keep]=np.linalg.lstsq(X[:,keep],y,rcond=None)[0]
  e=(y-X@b)*np.sqrt(n/(n-len(keep)))
  det=static@b[[j for j in range(K) if j not in lv+dy+[rho]]]
  rng=np.random.default_rng(SEED)
  draws=[]
  for begin in range(0,B,400):
   size=min(400,B-begin)
   err=(2*rng.integers(0,2,(size,n))-1)*e
   # Condition on observed states before first fitted observation.
   Z=np.empty((size,n,A.shape[1]))
   Z[:,0]=A[0]
   Y=det+err
   for j in range(n):
    Y[:,j]+=Z[:,j]@b[[rho]+dy]
    if j+1<n:
     Z[:,j+1,0]=Z[:,j,0]+Y[:,j]
     Z[:,j+1,1]=Y[:,j]
     Z[:,j+1,2:]=Z[:,j,1:-1]
   st=stats(Y,Z)
   draws.append(np.column_stack(st))
  d=np.vstack(draws)
  assert np.isfinite(d).all()
  for idx,key,value in ([(2,'Fx',Fx)] if block else [(0,'F',F0),(1,'t_joint',t)]):
   z=d[:,idx]
   result[key+'_cv']=np.quantile(z,.05 if idx==1 else .95)
   result[key+'_p']=(1+np.sum(z<=value if idx==1 else z>=value))/(B+1)
  if block: result['restricted_rho']=b[rho]
 return result
rows=[]
for name in s.index:
 r,i=design(name)
 ans=simulate(r,i)
 np.testing.assert_allclose([ans['F'],ans['t']],s.loc[name,['F_bounds','t_rho']].astype(float).values,atol=1e-8)
 rows.append(dict(spec=name,**ans))
 print(name,ans,flush=True)
pd.DataFrame(rows).to_csv(ck/'bounds.csv',index=False)
