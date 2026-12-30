"""Render Figures 1–4 in the directory of this script. Run with --spec-only for Figure 3."""
from pathlib import Path
import sys
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as md
import pandas as pd
import numpy as np
from matplotlib.lines import Line2D
root=Path(__file__).resolve().parent
ink='#172f47';blue='#225d99'; orange='#b04a19'; teal='#00776e'; grid='#d9e2ea'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,
 'axes.titleweight':'bold','axes.labelsize':8.6,'legend.fontsize':8.4,'xtick.labelsize':8.2,
 'ytick.labelsize':8.2,'axes.spines.top':False,'axes.spines.right':False,
 'axes.spines.left':False,'axes.edgecolor':grid,'axes.labelcolor':ink,'text.color':ink,
 'xtick.color':ink,'ytick.color':ink,'axes.axisbelow':True,'axes.titlecolor':ink,
 'lines.linewidth':1.65,'legend.frameon':False,'xtick.major.size':0,'ytick.major.size':0})
def finish(fig,name):
    fig.savefig(root/(name+'.png'),dpi=360,facecolor='white',bbox_inches='tight',pad_inches=.06)
    plt.close(fig)
def timed(ax,dates,title):
    ax.grid(axis='y',color=grid,lw=.6)
    ax.set_title(title,loc='left',pad=7)
    ax.set_xlim(dates[0],dates[-1])
    ax.xaxis.set_major_locator(md.YearLocator(2))
    ax.xaxis.set_major_formatter(md.DateFormatter('%Y'))
def specs():
    t=pd.read_csv(root/'nardl_audited_output/summary_all_specs.csv').set_index('spec',verify_integrity=True)
    # The original manuscript's A1 order. Never use free-text labels as model identifiers.
    ids=('food nonfood all rel food_no_events food_sa food_usd_eop food_thr_0.2pct '
         'food_fao_cereals food_remit_inflow food_remit_russia food_no_rub food_brent_mprate '
         'food_kzt food_pre_war food_war_mar_only food_war_months food_2016_2025 '
         'food_from_2016 food_pre_peg food_rich_dynamics food_hac8').split()
    cols=['SR_cum12_pos','SR_cum12_neg','SR_asym12','SR_asym12_lo','SR_asym12_hi']
    if set(t.index)!=set(ids+['food_symmetric']) or set(cols)-set(t.columns):
        raise ValueError('Check specification names and required fields: '+str(cols))
    s=t.loc[ids,cols]
    p,n,d,lo,hi=s.to_numpy().T
    if not (np.isfinite(s.to_numpy()).all() and np.allclose(p-n,d) and (lo<=d).all() and (d<=hi).all()):
        raise ValueError('Missing or inconsistent estimates or confidence limits')
    y=np.arange(len(ids))
    fig,(a,b)=plt.subplots(1,2,figsize=(7.45,5.85),sharey=True)
    fig.subplots_adjust(left=.30,right=.98,top=.86,bottom=.08,wspace=.18)
    a.set_yticks(y,ids,fontsize=8.7)
    a.set_ylim(len(y)-.45,-.55)
    for ax in (a,b):
        ax.axhspan(-.5,.5,color='#deebf5',zorder=-4)
        for j in y[2::2]: ax.axhspan(j-.5,j+.5,color='#f1f5f8',zorder=-4)
        ax.grid(axis='x',color=grid,lw=.6)
        ax.axhline(3.5,c='#90a5b7',lw=.85)
    a.get_yticklabels()[0].set_fontweight('bold')
    a.set_title('A   Cumulative slopes',loc='left',pad=24)
    b.set_title('B   Difference in slopes',loc='left',pad=24)
    a.set_xlim(-.025,.835);a.set_xticks(np.arange(5)*.2)
    a.hlines(y,p,n,color='#94a9b9',lw=1)
    a.scatter(p,y-.075,s=20,c=orange,marker='o',label='Depreciation',zorder=4)
    a.scatter(n,y+.075,s=20,c=teal,marker='D',label='Appreciation',zorder=4)
    a.legend(loc='lower left',bbox_to_anchor=(-.025,1.002),borderaxespad=0,ncol=2,
             columnspacing=.7,handlelength=.9,handletextpad=.3,fontsize=8.1)
    b.text(0,1.018,'m⁺(12) − m⁻(12) with 90% CI',fontsize=8.4,transform=b.transAxes)
    b.set_xlim(-.94,.66);b.set_xticks([-.8,-.4,0,.4]);b.axvline(0,c=ink,lw=1,ls='--')
    b.errorbar(d,y,xerr=[d-lo,hi-d],fmt='o',markersize=4.2,ecolor=blue,color=ink,
               capsize=2.6,elinewidth=1.2)
    finish(fig,'fig_spec_curve')
    print('Figure 3:',len(ids),'rows;',sum((lo<=0)&(hi>=0)),'intervals include zero.')
def fx():
    x=pd.read_csv(root/'data_clean_monthly_final.csv',index_col='date',parse_dates=['date']).usdkgs_avg
    assert x.index.equals(pd.date_range('2010-01-01','2026-09-01',freq='MS')) and (x>0).all()
    dx=np.log(x).diff().fillna(0)
    p=dx.clip(lower=0).cumsum();n=dx.clip(upper=0).cumsum()
    assert np.allclose(p+n,np.log(x/x.iloc[0]))
    fig,(a,b)=plt.subplots(2,1,figsize=(7.1,3.9),sharex=True,gridspec_kw={'hspace':.43})
    timed(a,x.index,'A   Monthly average USD/KGS');timed(b,x.index,'B   Cumulative log changes since January 2010')
    a.set_ylabel('KGS per USD');a.set_ylim(40,103);a.set_yticks([40,55,70,85,100])
    a.plot(x,color=blue)
    a.scatter(x.idxmax(),x.max(),c=blue,s=16,zorder=3)
    a.annotate('Mar 2022   98.76',(x.idxmax(),x.max()),xytext=(-9,-4),textcoords='offset points',ha='right',size=8.5)
    b.axhline(0,lw=.7,color=ink);b.set_ylabel('Log points')
    b.plot(p,color=orange,label='Depreciation  x⁺');b.plot(n,color=teal,ls='--',label='Appreciation  x⁻')
    b.set_yticks([-.75,0,.75,1.5]);b.set_ylim(-.96,1.68)
    b.legend(loc='upper left',fontsize=8.2,handlelength=1.9,borderaxespad=.12)
    finish(fig,'fig_fx_decomposition')
def multipliers():
    m=pd.read_csv(root/'nardl_audited_output/food_sr_multipliers_ln_usdkgs_avg_pos.csv')
    assert np.array_equal(m.h,np.arange(37)) and np.allclose(m.m_pos-m.m_neg,m.asym)
    fig,(a,b)=plt.subplots(1,2,figsize=(7.3,2.98),gridspec_kw={'wspace':.30})
    for ax,ttl in zip((a,b),['A   Food CPI elasticities','B   Difference in slopes']):
        ax.set_title(ttl,loc='left',pad=23)
        ax.set_xlabel('Months after the change',labelpad=6)
        ax.set_xticks(np.arange(0,37,6));ax.set_xlim(0,36)
        ax.grid(axis='y',color=grid,lw=.6)
    for ax,col,color,ls,label in [(a,'m_pos',orange,'-','Depreciation'),(a,'m_neg',teal,'--','Appreciation'),(b,'asym',blue,'-','m⁺(h) − m⁻(h)')]:
        ax.fill_between(m.h,m[col+'_lo'],m[col+'_hi'],color=color,alpha=.15,lw=0)
        ax.plot(m.h,m[col],ls=ls,color=color,label=label)
    a.set_ylim(0,.73);a.set_yticks([0,.2,.4,.6])
    b.set_ylim(-.55,.43);b.set_yticks([-.4,-.2,0,.2,.4]);b.axhline(0,lw=.85,ls=':',color=ink)
    for ax in (a,b):ax.legend(loc='lower left',bbox_to_anchor=(-.02,1.004),borderaxespad=0,ncol=2,handlelength=1.45,columnspacing=.8,handletextpad=.35,fontsize=8)
    finish(fig,'fig_multipliers_sr_food')
def stability():
    import nardl_analysis_audited as a
    cfg={**a.CONFIG,'DATA_PATH':str(root/'data_clean_monthly_final.csv')}
    data=a.load_data(cfg);spec=a.resolve_spec('food',cfg)
    L,meta=a.build_levels(data,spec);fixed=a.build_fixed(L.index,spec,cfg)
    s=pd.read_csv(root/'nardl_audited_output/summary_all_specs.csv').set_index('spec').loc['food']
    p,qa,ql=map(int,s['p/qa/ql'].split('/'))
    y,X,info=a.build_design(L,meta,fixed,p,qa,ql,max(p,qa,ql),with_levels=True)
    res=a.OLS(y,X);cu=a.cusum_tests(res,alpha=.05)
    assert res.nobs==s.n==198 and res.k==25 and (p,qa,ql)==(2,1,0)
    dates=cu['dates'];c=cu['cusum'];b=cu['cusum_bound'];sq=cu['cusumsq'];lo=cu['cusumsq_center']-cu['c0'];hi=lo+2*cu['c0']
    z=pd.DataFrame(dict(CUSUM=c,bound=b,margin=b-abs(c),CUSUMSQ=sq,lower=lo,upper=hi,margin_sq=np.minimum(sq-lo,hi-sq)),index=dates)
    for col,flag in [('margin','CUSUM_out'),('margin_sq','CUSUMSQ_out')]:
        print(col,z[col].idxmin(),z[col].min())
        assert (z[col].min()<0)==s[flag]
    z.to_csv(root/'food_uecm_stability.csv',index_label='date')
    fig,axes=plt.subplots(2,1,figsize=(7.05,4.05),sharex=True,gridspec_kw={'hspace':.52})
    for ax,title,vals,low,high,color in zip(axes,['A   CUSUM','B   CUSUMSQ'],[c,sq],[-b,lo],[b,hi],[blue,teal]):
        timed(ax,dates,title)
        for line in (low,high):ax.plot(dates,line,c=orange,ls='--',lw=1.2)
        ax.plot(dates,vals,color=color,lw=1.55)
        ax.legend(handles=[Line2D([],[],c=orange,lw=1.2,ls='--',label='Indicative 5% limits')],loc='lower right',bbox_to_anchor=(1,1.01),borderaxespad=0)
    axes[0].axhline(0,c=ink,lw=.6);axes[0].set_yticks([-40,-20,0,20,40])
    axes[1].set_yticks([0,.25,.5,.75,1]);axes[1].set_ylim(-.2,1.2)
    j=z.margin_sq.argmin()
    axes[1].annotate('Apr 2020',(dates[j],sq[j]),xytext=(-6,34),textcoords='offset points',ha='center',fontsize=8,arrowprops={'arrowstyle':'-','color':ink,'lw':.8})
    finish(fig,'fig_stability_ecm_food')
if __name__=='__main__':
    specs()
    if '--spec-only' not in sys.argv:
        fx();multipliers();stability()
