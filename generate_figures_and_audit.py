import pathlib,zipfile,pandas as pd,numpy as np,shutil,json,hashlib
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=pathlib.Path.cwd(); r=pathlib.Path(__file__).resolve().parent; o=r/'regenerated'; o.mkdir(exist_ok=True); z=zipfile.ZipFile(p/'results_camera_ready_v1.zip'); a=zipfile.ZipFile(p/'5G_V2_AUDIT_20261224_203911.zip')
# Original outputs are already included in results/.
for f in p.glob('5G_ICISPA2026*.ipynb'): (r/'notebooks').mkdir(exist_ok=True);shutil.copy(f,r/'notebooks')
manifest=json.loads(z.read('manifest.json')); print(manifest)
(r/'requirements.txt').write_text('\n'.join(f'{k}=={v}' for k,v in manifest['versions'].items()).replace('sklearn==','scikit-learn==')+'\nshap\njoblib\nmatplotlib\n')
read=lambda z,n:pd.read_csv(z.open(n))
s=read(z,'station_fold_metrics.csv'); t=read(z,'station_time_fold_metrics.csv'); b=read(a,'paired_station_bootstrap.csv'); prof=read(a,'profiling.csv'); sh=read(a,'shap_fold.csv'); cov=read(z,'coverage_ru.csv'); h=read(a,'histgb_station_errors.csv')
order=['GroupedMean','LR','RF100_1','RF100_5','RF','HistGB','XGB','CatBoost','LightGBM']; labels=['Grouped mean','LR','RF100-1','RF100-5','RF250','HistGB','XGBoost','CatBoost','LightGBM']; names=dict(zip(order,labels))
# verify saved prediction identities and station/time partitions against merged data, independently of sklearn fold ordering
D=pd.read_csv(p/'merged_dataset_preview.csv'); D.Time_parsed=pd.to_datetime(D.Time_parsed); cut=sorted(D.Time_parsed.unique())[126]; checks=[]; groups=[]
for k in range(10):
 ref=read(z,f'station/{k:02d}_HistGB.csv'); held=set(ref.BS); groups.append(held)
 for protocol in ['station','station_time']:
  mask=D.BS.isin(held); mask=mask & (D.Time_parsed>=cut) if protocol=='station_time' else mask
  ids=set(D.index[mask]); train=~D.BS.isin(held); train=train & (D.Time_parsed<cut) if protocol=='station_time' else train
  for m in order:
   x=read(z,f'{protocol}/{k:02d}_{m}.csv'); d=D.iloc[x.row_id.to_numpy()]; assert x.row_id.is_unique and set(x.row_id)==ids and np.array_equal(x.BS,d.BS) and np.allclose(x.Energy,d.Energy) and np.array_equal(pd.to_datetime(x.Time_parsed),d.Time_parsed) and np.isfinite(x.prediction).all(); checks.append([protocol,k,m,int(train.sum()),len(x),len(held)])
assert len(set.union(*groups))==923 and sum(map(len,groups))==923
pd.DataFrame(checks,columns=['protocol','fold','model','reconstructed_train','test','held_stations']).to_csv(r/'split_identity_audit.csv',index=False)
print('verified',len(checks),cut)
plt.rcParams.update({'font.size':8,'font.family':'DejaVu Serif'})
fig,ax=plt.subplots(figsize=(3.45,2.35)); q=b[(b.protocol=='station')&b.model.isin(['XGB','LightGBM','CatBoost','RF','RF100_5','RF100_1'])].set_index('model').loc[['XGB','LightGBM','CatBoost','RF100_5','RF','RF100_1']]; y=np.arange(len(q));ax.errorbar(q.delta_vs_HistGB,y,xerr=[q.delta_vs_HistGB-q.CI_low,q.CI_high-q.delta_vs_HistGB],fmt='o',color='#174d70',capsize=3);ax.axvline(0,color='gray',ls='--');ax.set_yticks(y,[names[m] for m in q.index]);ax.invert_yaxis();ax.set_xlabel('Station MAE difference vs. HistGB');fig.tight_layout();fig.savefig(o/'paired.pdf');plt.close(fig)
fig,ax=plt.subplots(figsize=(3.45,2.1));q=cov.sort_values('mean');ax.barh(q.RUType,q['mean']*100,color='#376b87');ax.set_xlabel('Observed station-hour pairs (%)');fig.tight_layout();fig.savefig(o/'coverage.pdf');plt.close(fig)
fig,ax=plt.subplots(figsize=(3.45,2.1));q=sh.groupby(['model','feature']).mean_abs_SHAP.mean().unstack(0); fs=q.HistGB.nlargest(5).index; q.loc[fs,['HistGB','XGB','LightGBM','CatBoost']].plot.barh(ax=ax,width=.8);ax.set_yticklabels([f.split('__')[-1] for f in fs]);ax.invert_yaxis();ax.set_xlabel('Mean absolute SHAP');ax.legend(fontsize=6,loc='lower right');fig.tight_layout();fig.savefig(o/'shap.pdf');plt.close(fig)
for f in o.glob('*.pdf'): (r/'figures').mkdir(exist_ok=True);shutil.copy(f,r/'figures')
def table(df):
 g=df.groupby('model');return '\n'.join(names[m]+' & '+' & '.join(f'{g[k].mean()[m]:.3f} $\\pm$ {g[k].std()[m]:.3f}' for k in ['MAE','RMSE','MAPE','R2'])+r' \\' for m in order)
(o/'spatial.tex').write_text(table(s));(o/'temporal.tex').write_text(table(t))
(o/'profile.tex').write_text('\n'.join(names[m]+' & '+' & '.join(f'{v:.3f}' for v in prof.groupby('model')[['train_s','us_sample','pickle_MB','joblib_zlib3_MB']].mean().loc[m])+r' \\' for m in ['HistGB','XGB','LightGBM','CatBoost']))
(r/'README.md').write_text('''# ICISPA 2026 reproducibility package\n\nThe two notebooks are the original executed experiment designs. Results/V1 and V2 contain the supplied outputs, including per-fold predictions and station bootstrap summaries. Obtain BSinfo.csv, CLstat.csv and ECstat.csv from https://huggingface.co/datasets/netop/5G-Network-Energy-Consumption and place them in Google Drive/MyDrive/5G_ICISPA2026/00_original_data. Run V1 then V2 in Colab; use fresh output directories to avoid overwriting results. The original manifest records versions and input hashes; SHAP version was not recorded. The optional merged preview is not redistributed. Verify publisher terms before redistributing raw data or derived predictions.\n\nThe split identity audit reconstructs held-out groups from saved predictions and checks every model against the merged preview. It cannot prove the historical fit actually used only the reconstructed training rows. V2 SHAP outputs are aggregate importances, not individual explanations. Timing is batch throughput, not single-request latency. Bootstrap intervals are marginal, conditional on fitted predictions.\n''')
