"""Recompute Tables IV-VI, the coverage reweighting and grouped SHAP from the saved outputs.
Run from the repository root: python reproduce_extra.py"""
import glob, pandas as pd
def load(p):
    f=sorted(glob.glob(f'results/V1/{p}/[0-9][0-9]_*.csv')); assert f, f'no predictions for {p}'
    d=pd.concat([pd.read_csv(x,parse_dates=['Time_parsed']) for x in f]); d['ae']=(d.Energy-d.prediction).abs(); return d
S,T=load('station'),load('station_time')
same=S.merge(T[['model','BS','Time_parsed']],on=['model','BS','Time_parsed'])
fm=lambda d: d.groupby(['model','fold']).ae.mean().groupby('model').mean()
print('\nTable IV\n',pd.DataFrame({'S':fm(same),'ST':fm(T)}).round(3))
B=['HistGB','XGB','LightGBM','CatBoost']
st=S[S.model.isin(B)].groupby(['model','RUType','BS']).ae.mean()
print('\nTable V (macro-MAE)\n',st.groupby(['RUType','model']).mean().unstack().round(3))
h=S[S.model=='HistGB'].copy(); h['q']=pd.qcut(h.Energy,4); h['res']=h.Energy-h.prediction; h['ape']=100*h.ae/h.Energy
print('\nTable VI\n',h.groupby('q',observed=True)[['ae','ape','res']].mean().round(3))
print('\nReweighted MAE')
for m in B:
    d=S[S.model==m]; N=d.groupby('RUType').BS.nunique()
    c=d.groupby(['RUType','Time_parsed']).ae.mean(); w=N.reindex(c.index.get_level_values(0)).to_numpy()
    print(m,'type:',round((d.groupby('RUType').ae.mean()*N).sum()/N.sum(),3),'type x hour:',round((c.to_numpy()*w).sum()/w.sum(),3),'panel covered:',round(w.sum()/(168*N.sum()),3))
s=pd.read_csv('results/V2/shap_fold.csv')
s['g']=s.feature.str.replace('num__','').str.replace(r'cat__(RUType|Mode|Frequency)_.*',r'\1',regex=True)
print('\nGrouped SHAP\n',s.groupby(['model','fold','g']).mean_abs_SHAP.sum().groupby(['model','g']).mean().unstack(0).sort_values('HistGB',ascending=False).round(3))
