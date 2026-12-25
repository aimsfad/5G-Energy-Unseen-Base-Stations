"""Regenerate the four data figures of the paper (Times-like 8 pt labels).
Usage: python make_figures.py <protocol-S prediction dir> <audit dir> <output dir>"""
import sys,glob,pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
src,aud,out=sys.argv[1:4]
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':8,'axes.labelsize':8,'axes.titlesize':8,
 'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'pdf.fonttype':42})
def load(m): return pd.concat([pd.read_csv(f,parse_dates=['Time_parsed']) for f in sorted(glob.glob(f'{src}/[0-9][0-9]_{m}.csv'))])
def save(fig,name): fig.tight_layout(); fig.savefig(f'{out}/{name}.pdf',dpi=300); plt.close(fig)
d={m:load(m) for m in ['HistGB','XGB','LightGBM','CatBoost']}; h=d['HistGB']

c=h.groupby('Time_parsed').size(); cut=pd.Timestamp('2023-01-06 07:00')
fig,ax=plt.subplots(figsize=(3.5,1.9)); ax.plot(c.index,c.values,color='#174d70',lw=1)
ax.axvline(cut,color='#b5472d',ls='--',lw=1); ax.text(cut,890,' ST test',color='#b5472d',va='top')
ax.set_ylim(0,923); ax.set_ylabel('Observed stations'); ax.set_xlabel('Date (January 2023)')
ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%d')); save(fig,'coverage_time')

fig,(a,b)=plt.subplots(1,2,figsize=(6.4,2.5))
m=a.hexbin(h.Energy,h.prediction,gridsize=55,norm=LogNorm(),mincnt=1); a.plot([0,100],[0,100],'--',color='gray',lw=.8)
a.set_xlabel('Observed energy'); a.set_ylabel('Estimated energy'); a.set_title('(a) Out-of-fold estimates'); fig.colorbar(m,ax=a,label='Count')
m=b.hexbin(h.prediction,h.Energy-h.prediction,gridsize=55,norm=LogNorm(),mincnt=1); b.axhline(0,ls='--',color='gray',lw=.8)
b.set_xlabel('Estimated energy'); b.set_ylabel('Observed $-$ estimated'); b.set_title('(b) Residuals'); fig.colorbar(m,ax=b,label='Count')
save(fig,'diagnostics')

def mae(z): return (z.Energy-z.prediction).abs().groupby(z.BS).mean()
base=mae(h); fig,ax=plt.subplots(figsize=(3.5,2.0))
for n,col,ls in [('XGB','#e8862d','-'),('LightGBM','#3a9a4a','--'),('CatBoost','#b5332d','-.')]:
    x=np.sort((mae(d[n])-base).values); ax.plot(x,np.arange(1,len(x)+1)/len(x),color=col,ls=ls,lw=1.2,label='XGBoost' if n=='XGB' else n)
ax.axvline(0,color='gray',lw=.8); ax.set_xlim(-.8,.8); ax.set_xlabel('Station MAE difference (competitor $-$ HistGB)'); ax.set_ylabel('Fraction of stations'); ax.legend(); save(fig,'delta_cdf')

names={'XGB':'XGBoost','LightGBM':'LightGBM','CatBoost':'CatBoost','RF100_5':'RF100-5','RF':'RF250','RF100_1':'RF100-1'}
q=pd.read_csv(f'{aud}/paired_station_bootstrap.csv'); q=q[q.protocol=='station'].set_index('model').loc[list(names)]; y=np.arange(len(q))
fig,ax=plt.subplots(figsize=(3.5,2.2)); ax.errorbar(q.delta_vs_HistGB,y,xerr=[q.delta_vs_HistGB-q.CI_low,q.CI_high-q.delta_vs_HistGB],fmt='o',ms=4,color='#174d70',capsize=3)
ax.axvline(0,color='gray',ls='--'); ax.set_yticks(y,list(names.values())); ax.invert_yaxis(); ax.set_xlabel('Station MAE difference vs. HistGB'); save(fig,'paired')

s=pd.read_csv(f'{aud}/shap_fold.csv').groupby(['model','feature']).mean_abs_SHAP.mean().unstack(0)
fs=s.HistGB.nlargest(5).index; z=s.loc[fs,['HistGB','XGB','LightGBM','CatBoost']].rename(columns={'XGB':'XGBoost'})
fig,ax=plt.subplots(figsize=(3.5,2.1)); z.plot.barh(ax=ax,width=.8); ax.set_yticklabels([f.split('__')[-1] for f in fs]); ax.set_ylabel(''); ax.invert_yaxis(); ax.set_xlabel('Mean absolute SHAP value'); ax.legend(loc='lower right'); save(fig,'shap')
