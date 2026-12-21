from pathlib import Path
import warnings
warnings.filterwarnings('ignore',message=r"'penalty' was deprecated in version 1\.8.*",category=FutureWarning,module=r'sklearn\.linear_model\._logistic')
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,log_loss
from threadpoolctl import threadpool_limits
from selftest_wave02 import fixture
import run_jkms_wave05 as v
import run_wave02 as w

def main():
    checks=[]
    def check(name,ok):
        if not ok:raise AssertionError(name)
        checks.append(name);print('PASS',name,flush=True)
    root=Path(__file__).resolve().parent;out=root/'outputs';p02=out/'jkms_wave02a_20261207-102317.zip';p03=out/'jkms_wave03_20261207-104532.zip';p04=out/'jkms_wave04_20261207-111950.zip'
    locks,*_=v.admission(root,p02,p03,p04,environment=False);check('actual 41 locks + 28 prior output hashes + 4 runners',len(locks)==41)
    check('protocol bytes fixed',w.sha(root/v.PROTOCOL)==v.PROTOCOL_SHA)
    y=np.array([0,1,1,0,1,0]);p=np.array([.3,.3,.7,.7,.99,.1]);wt=np.array([0,3,1,2,1,4]);a=v.OrderedScores(y,p).metrics(wt)
    check('weighted tie metrics equal sklearn',np.allclose(a,[roc_auc_score(y,p,sample_weight=wt),average_precision_score(y,p,sample_weight=wt),brier_score_loss(y,p,sample_weight=wt),log_loss(y,p,sample_weight=wt)],atol=1e-13))
    data=fixture();x=v.design(data['mimic'],'integrated',360);z=v.design(data['mimic'],'integrated',1440)
    h=v.hybrid(x,z,True,False);cols=[f'{k}_{s}' for k in v.VITAL for s in v.STATS];check('vital block exact including NaNs; other columns unchanged',h[cols].equals(z[cols]) and h.drop(columns=cols).equals(x.drop(columns=cols)))
    check('factorial corners identity',v.hybrid(x,z,False,False).equals(x) and v.hybrid(x,z,True,True).equals(z))
    try:v.hybrid(x,z.iloc[::-1],True,True)
    except RuntimeError:check('misaligned state rejected',True)
    else:raise AssertionError('misalignment accepted')
    with threadpool_limits(limits=1):
        train,y6,ctx,_=w.prepare(data);scores,tr=v.scores24(data,train,y6,ctx)
        check('synthetic LR/RF/XGB + LR refit and 20 scores each',all(len(p)==20 for p in scores.values()) and tr['n']>0)
        check('identical 24h risk set',all(len(s)==len(ctx[src,24]['y']) for src,p in scores.items() for s in p.values()))
        refs=[[],[],[]]
        for src,p in scores.items():
            c=ctx[src,24];y=c['y']
            for i,tag,name in [(0,'lr_h6','static6_integrated'),(0,'lr_h24','integrated_lr'),(1,'rf_h6','static6_random_forest'),(1,'rf_h24','random_forest'),(1,'xgb_h6','static6_xgboost'),(1,'xgb_h24','xgboost'),(2,'lr_refit_h24','landmark_specific_lr')]:
                refs[i].append(dict(cohort=c['cohort'],landmark_h=24,model=name,n=len(y),events=int(y.sum()),**v.point(y,p[tag]),mean_pred_risk=p[tag].mean()))
        refs=list(map(pd.DataFrame,refs));g=v.gate_scores(ctx,scores,*refs);check('prior score gate exact match',len(g)==84 and all(r['status']=='PASS' for r in g))
        refs[0].loc[0,'auroc']+=.001
        try:v.gate_scores(ctx,scores,*refs)
        except RuntimeError:check('prior score drift rejected',True)
        else:raise AssertionError('gate accepted drift')
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs=[pool.submit(v.lane_inference,ctx,scores,k,12) for k in 'ABC']+[pool.submit(v.site_lane,data,ctx,scores,12)]
            results=[f.result() for f in jobs]
        for k,r in zip('ABCD',results):v.validate_lane(k,r,12)
        check('all four production output gates pass',True)
        bad=results[0]['wave05_a_contrasts'].pop()
        try:v.validate_lane('A',results[0],12)
        except RuntimeError:check('incomplete output grid rejected',True)
        else:raise AssertionError('incomplete grid accepted')
        results[0]['wave05_a_contrasts'].append(bad)
        for k,r,n in zip('abc',results,[72,120,24]):
            rows=r[f'wave05_{k}_contrasts'];check('lane '+k+' full contrast grid',len(rows)==n and all(t['valid_replicates']>=11 for t in rows))
            lookup={(t['cohort'],t['score']):t for t in r[f'wave05_{k}_metrics']};spec=v.contrasts(k.upper());check('lane '+k+' point reconciliation and adjusted AUROC',all(abs(t['delta']-sum(coef*lookup[t['cohort'],s][t['metric']] for s,coef in spec[t['contrast']].items()))<1e-12 and (t['adjusted_low'] is not None)==(t['metric']=='auroc') for t in rows))
        sites=results[3]['wave05_d_site_distribution'];check('site aggregates no IDs, 78 rows',len(sites)==78 and all(r['eligible_sites']==6 and 'hospital' not in r for r in sites))
        data['eicu']['hospital']='ONE';s=v.site_lane(data,ctx,scores,12)['wave05_d_site_distribution'];check('site suppression with fewer than 5 sites',all(r['status']=='SUPPRESSED' and r['eligible_sites'] is None for r in s))
    print(f'WAVE05 {len(checks)}/{len(checks)} PASS — synthetic and archive checks only')
if __name__=='__main__':main()
