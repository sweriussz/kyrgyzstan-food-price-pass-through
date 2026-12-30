"""Compare each quantitative cell to displayed precision and verify the embedded PNG bytes."""
from models import *
from docx import Document
from zipfile import ZipFile
import hashlib,sys
file=Path(sys.argv[1] if len(sys.argv)>1 else 'paper.docx')
d=Document(file)
def rows(j):
 return [[c.text.strip().replace('−','-') for c in row.cells] for row in d.tables[j].rows[1:]]
def yes(b):return 'yes' if b else 'no'
audit=[]
def test(section,n,col,shown,value):
 if isinstance(value,(list,tuple)):
  import re
  tokens=re.findall(r'<?-?\d+(?:\.\d+)?',shown)
  assert len(tokens)==len(value),(section,n,col,shown,value)
  for j,(t,v) in enumerate(zip(tokens,value)):test(section,n,col+'.'+str(j+1),t,v)
  return
 if isinstance(value,str): ok=shown==value
 elif pd.isna(value):ok=shown=='—'
 elif shown.startswith('<'):ok=value<float(shown[1:])
 else:
  dp=len(shown.split('.')[1]) if '.' in shown else 0
  ok=abs(float(shown)-value)<=.50000001*10**-dp
 audit.append([section,n,col,shown,value,ok])
def line(section,r,values,start=1):
 assert len(values)==len(r)-start,(section,r)
 for j,v in enumerate(values,start): test(section,r[0],str(j+1),r[j],v)
for r in rows(0):
 n=r[0];v=raw['cpi_'+n[:-3]+'_mm']-100 if n.endswith('_pp') else raw[n]
 line('T1',r,[v.count(),v.mean(),v.std(),v.min(),v.max()],4)
ur=pd.read_csv(out/'unit_roots.csv',index_col=0)
for r in rows(5):
 v=ur.loc[r[0]].tolist()
 v[-1]=v[-1].replace('+тренд',' + trend')
 line('T2',r,v)
label={'нет':'no cointegration','вырожденный (ρ≈0)':'degenerate (ρ≈0)','неопределённо':'inconclusive','ЕСТЬ':'cointegrated'}
for r in rows(6):
 v=s.loc[r[0]]
 line('T3',r,[v.n,v['p/qa/ql'],v.F_bounds,[2.62,v.F_crit5_I1],v.rho,v.t_rho,label[v.coint],[v.L_pos,v.L_pos_p],[v.L_neg,v.L_neg_p],v.LR_asym_p])
def impact(n):
 b=pd.read_csv(out/(n+'_sr_coefficients.csv'),index_col=0)
 return [b.loc['D.ln_usdkgs_avg_'+sign+'.L0',['coef','p']].tolist() for sign in ['pos','neg']]
for r in rows(7):
 v=s.loc[r[0]]
 line('T4',r,[v.SR_n,v['SR_p/qa/ql'],*impact(r[0]),[v.SR_cum6_pos,v.SR_cum6_neg],[v.SR_cum12_pos,v.SR_cum12_neg],v.SR_adjR2,v.SR_BG12_p])
for r in rows(8):
 v=s.loc[r[0]]
 line('T5',r,[[v.SR_cum12_pos,v.SR_cum12_neg],v.SR_asym_p,[v.SR_asym12,v.SR_asym12_lo,v.SR_asym12_hi]])
food=s.loc['food'];nf=s.loc['nonfood']
asym=s.drop('food_symmetric')
m=pd.read_csv(out/'food_sr_multipliers_ln_usdkgs_avg_pos.csv')
assert all(b>0 and p<.05 for b,p in impact('food')) and m.loc[12,['m_pos_lo','m_neg_lo']].min()>0
assert all(p>.05 for b,p in impact('rel')) and all(food[k]>nf[k] for k in ['SR_impact_pos','SR_impact_neg','SR_cum12_pos','SR_cum12_neg'])
assert (asym.SR_asym_p>.05).all() and (asym.SR_asym12_lo<0).all() and (asym.SR_asym12_hi>0).all()
assert (m.asym_lo<0).all() and (m.asym_hi>0).all()
for r,t in zip(rows(9),['Supported in the short run','Larger food point estimates. Neither relative-price impact slope is significant.','Unsupported. Failure to reject equality does not establish symmetry.']):
 test('T6',r[0],'Outcome',r[2],t)
for r in rows(10):
 v=s.loc[r[0]];sym=r[0]=='food_symmetric'
 line('A1',r,[v['sample'],v.n,v.F_bounds,v.F_crit5_I1,v.rho,label[v.coint],v.LR_asym_p,[v.SR_impact_pos,v.SR_impact_neg],[v.SR_cum12_pos,v.SR_cum12_neg],v.SR_asym_p,[v.SR_asym12] if sym else [v.SR_asym12,v.SR_asym12_lo,v.SR_asym12_hi],v.RESET_p,'—' if sym else yes(v.CUSUM_out)])
za=pd.read_csv(ck/'roots_full.csv')
za=za[za.test=='ZA'].set_index(['series','form','model'])
for r in rows(11):
 v=za.loc[r[0],'diff' if r[1]=='first difference' else 'level','c' if r[2]=='level shift' else 'both']
 line('A2',r,[v.stat,v.cv5,v['break'],yes(v.reject)],3)
D=pd.read_csv(ck/'diagnostics.csv').set_index(['spec','model'])
def diagrow(n,model):
 b=D.loc[n,model];c=D.loc[n,'SR']
 return [b.BG12_p,b.BP_p,b.JB_p,b.RESET_p,yes(b.CUSUM_out),yes(b.CUSUMSQ_out)]+([b.BG6_p,b.ARCH6_p] if len(d.tables)>14 else [c.BG12_p,yes(c.CUSUMSQ_out)])
for j,typ in enumerate(['UECM','SR'] if len(d.tables)>14 else ['UECM']):
 assert [r[0] for r in rows(12+j)[:-1]]==list(s.index)
 for r in rows(12+j)[:-1]:line('A3_'+typ,r,diagrow(r[0],typ))
 counts=np.array([[v=='yes' if isinstance(v,str) else v<.05 for v in diagrow(n,typ)] for n in s.index]).sum(axis=0)
 line('A3_'+typ,rows(12+j)[-1],[str(n)+' of 23' for n in counts])
if len(d.tables)>14:
 B=pd.read_csv(ck/'bounds.csv',index_col='spec')
 for r in rows(16):
  line('A5.2',r,B.loc[r[0],['F','F_cv','F_p','t','t_joint_cv','t_joint_p','Fx','Fx_cv','Fx_p']].tolist())
 root=pd.read_csv(ck/'roots_full.csv').set_index(['series','form','test','model'])
 for r,n in zip(rows(15),pd.read_csv(ck/'partial_sums.csv').variable):
  def pair(form):return [root.loc[(n,form,'ADF_'+ic,'c'),'stat'] for ic in ('aic','bic')]
  line('A5.1',r,[pair('level'),pair('diff'),root.loc[(n,'diff','KPSS','c'),'stat'],root.loc[(n,'level','ZA','both'),'stat'],'I(1)'])
assert [r[0] for r in rows(10)]==list(s.index)
assert list(s.coint.value_counts())==[16,5,1,1] and list(s[s.coint_confirmed].index)==['food_pre_war']
for section,items in [('Abstract',[('impact+', '0.18',food.SR_impact_pos),('impact-', '0.21',food.SR_impact_neg),('month12+','0.37',food.SR_cum12_pos),('month12-','0.42',food.SR_cum12_neg),('Wald','0.830',food.SR_asym_p),('F','1.62',food.F_bounds),('min p','0.136',asym.SR_asym_p.min()),('negative','15',(asym.SR_asym12<0).sum()),('positive','7',(asym.SR_asym12>0).sum())]),
 ('Conclusions',[('min','-0.400',asym.SR_asym12.min()),('max','0.156',asym.SR_asym12.max()),('rho','-0.0307',food.rho),('cover zero','22',len(asym))])]:
 for k,txt,num in items:test(section,'claims',k,txt,num)
# Check the narrative anchors in the text and embedded equations, including OMML.
def normalized(p):
 return ''.join(x.text or '' for x in p._p.xpath('.//w:t|.//m:t')).replace('−','-').replace(' ','')
texts=[normalized(p) for p in d.paragraphs]
def find(prefix):return next(v for v in texts if v.startswith(prefix.replace(' ','')))
abstract=find('This paper asks')
conclusion=find('First, short-run')
for paragraph in (abstract,conclusion):
 for key in ['0.18','0.21','0.37','0.42','p=0.830','0.136','F=1.62','2.62','22']:
  assert key in paragraph,(key,paragraph)
assert '-0.0307' in conclusion
assert '15' in abstract and 'seven' in abstract and '-0.400' in conclusion and '+0.156' in conclusion
assert all(2<=food[k]/nf[k]<=3 for k in ['SR_impact_pos','SR_impact_neg'])
assert all(3<=food[k]/nf[k]<=5 for k in ['SR_cum12_pos','SR_cum12_neg'])
co=pd.read_csv(out/'food_sr_coefficients.csv',index_col=0)
assert co.at['D.ln_fao_food.L1','p']<.05 and co.at['D.ln_cpi_food_idx.L1','p']<.001
assert (co.loc[co.index.str.startswith(('D.ln_rub','D.ln_remit')),'p']>.05).all()
assert food.F_bounds<2.62 and len(s)==23 and len(asym)==22
if len(d.tables)>14:
 for model,prefix in [('UECM','For the main food UECM'),('SR','Across 23 UECMs')]:
  par=find(prefix)
  b=D.loc['food',model]
  for c in ['BG12_p','ARCH6_p','BP_p','JB_p','RESET_p']:
   token='p<0.001' if b[c]<.001 else 'p='+format(b[c],'.3f')
   assert token in par,(token,par)
   test('Diagnostics',model,c,token[1:].strip('='),b[c])
  for c in ['Pearson_K','excess']:
   token=format(b[c],'.2f')
   assert token in par
   test('Diagnostics',model,c,token,b[c])
 flags=pd.read_csv(ck/'outliers.csv')
 for name,model in [('food','UECM'),('food','SR'),('food_symmetric','SR')]:
  for _,v in flags[(flags.spec==name)&(flags.model==model)].iterrows():
   token=format(v.studentized,'.3f')
   assert token in find('For the main food UECM')
   test('Outliers',name+' '+model,v.date,token,v.studentized)
with ZipFile(file) as z:
 for j,name in enumerate(['fx_decomposition','multipliers_sr_food','spec_curve','stability_ecm_food'],2):
  sha=lambda data:hashlib.sha256(data).hexdigest()
  test('Figures',str(j-1),'SHA256',sha(z.read('word/media/image%d.png'%j)),sha(Path('fig_'+name+'.png').read_bytes()))
A=pd.DataFrame(audit,columns=['section','row','column','paper','replicated','match'])
A.to_csv(ck/('comparison.csv' if file.name=='paper.docx' else 'comparison_input.csv'),index=False)
print(A.groupby('section').match.agg(['sum','size']))
print(A[~A.match].to_string(index=False))
if file.name=='paper.docx':assert A.match.all()
