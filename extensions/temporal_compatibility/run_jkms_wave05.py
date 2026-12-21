#!/usr/bin/env python3
"""Wave05: predeclared retrospective state freshness, selective refresh and stability. Aggregate only."""
from __future__ import annotations
import argparse, hashlib, io, json, platform, warnings, zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib import metadata
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier
import run_wave02 as w
import run_jkms_wave03 as w3
import run_jkms_wave04 as w4
import run_jkms_apache_only as wa
from icu_stage7b_frozen_model import design, make_model, hash_holdout, VITAL, LAB, STATS
from icu_stage7c_prospective_landmarks import risk_labels

MODELS=('lr','rf','xgb'); HOURS=(6,12,18,24); METRICS=('auroc','auprc','brier','log_loss')
FAMILIES=6  # A/B/C x two cohorts, regardless of direction/results
PROTOCOL='JKMS_Wave05_PROTOCOL.md'
RUNNERS={'run_wave02.py':w3.RUNNER_SHA,'run_jkms_wave03.py':w4.RUN03,'run_jkms_wave04.py':wa.RUN04,'run_jkms_apache_only.py':'4c7a6f0e3dd75da8da61dcdc506b8def50955b028831925f830df97ace498bc0'}

def read_csv(path,name):
    with zipfile.ZipFile(path) as z:return pd.read_csv(io.BytesIO(z.read(name)))

def admission(root,p02,p03,p04,environment=True):
    locks=w.verify(root)
    for name,digest in RUNNERS.items():
        if w.sha(root/name)!=digest:raise RuntimeError('PRIOR_RUNNER_MISMATCH '+name)
    ref,prior=w3.prior_reference(p02);w4.verify03(p03,locks);wa.verify04(p04,locks)
    if prior['input_locks']!=locks:raise RuntimeError('PRIOR_LOCK_MISMATCH')
    if environment and (platform.python_version()!=prior['python'] or any(metadata.version(k)!=v for k,v in prior['versions'].items())):raise RuntimeError('USE_ACCEPTED_ENVIRONMENT')
    return locks,ref,read_csv(p03,'wave03_temporal_metrics.csv'),read_csv(p04,'wave04_refit_metrics.csv')

def models6(x,y):
    imp=lambda:SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)
    models={'lr':make_model(w.SEED),'rf':Pipeline([('imputer',imp()),('model',RandomForestClassifier(n_estimators=200,max_depth=8,min_samples_leaf=20,random_state=w.SEED,n_jobs=1))]),'xgb':Pipeline([('imputer',imp()),('model',XGBClassifier(n_estimators=200,max_depth=3,learning_rate=.05,subsample=1,colsample_bytree=1,random_state=w.SEED,n_jobs=1,tree_method='hist',eval_metric='logloss'))])}
    return {k:m.fit(x,y) for k,m in models.items()}

def hybrid(x6,x24,vital,lab):
    # Copy entire blocks, including NaNs; frozen imputer handles missingness.
    if not x6.index.equals(x24.index) or not x6.columns.equals(x24.columns):raise RuntimeError('STATE_ALIGNMENT')
    x=x6.copy()
    cols=[f'{v}_{s}' for v in ((VITAL if vital else [])+(LAB if lab else [])) for s in STATS]
    if cols:x.loc[:,cols]=x24[cols]
    return x

def scores24(data,train,y6,ctx):
    x6=design(data['mimic'],'integrated',360); models=models6(x6.loc[train],y6[train]);del x6
    d=data['mimic'];hold=np.array([hash_holdout(x,w.SEED) for x in d.group_id],bool);ok,y=risk_labels(d,'mimic',24);tr=ok&~hold
    if not w.enough(y[tr]) or np.any(tr&hold):raise RuntimeError('REFIT_TRAINING_GATE')
    refit=make_model(w.SEED).fit(design(d,'integrated',1440).loc[tr],y[tr]);out={}
    for src in ('mimic','eicu'):
        c=ctx[src,24]; mask=c['mask']; states={h:design(data[src],'integrated',h*60).loc[mask] for h in HOURS}
        p={}
        for k,m in models.items():
            for h,x in states.items():p[f'{k}_h{h}']=m.predict_proba(x)[:,1]
            for tag,v,l in [('vital',True,False),('lab',False,True)]:p[f'{k}_{tag}']=m.predict_proba(hybrid(states[6],states[24],v,l))[:,1]
        for h in (6,24):p[f'lr_refit_h{h}']=refit.predict_proba(states[h])[:,1]
        if any(not np.isfinite(s).all() or np.any((s<0)|(s>1)) or len(s)!=len(c['y']) for s in p.values()):raise RuntimeError('SCORE_INVALID')
        for tag,base in [('lr_h6','static6_integrated'),('lr_h24','integrated')]:
            if not np.allclose(p[tag],c['p'][base],rtol=0,atol=1e-10):raise RuntimeError('LR_REPLAY_SCORE_MISMATCH')
        out[src]=p
    return out,{'n':int(tr.sum()),'events':int(y[tr].sum()),'source':'MIMIC_DEVELOPMENT_ONLY'}

class OrderedScores:
    """Reuse fixed sort/tie groups for weighted cluster-resampled ROC/AP."""
    def __init__(self,y,p):
        self.y=np.asarray(y,dtype=float);self.p=np.asarray(p,dtype=float)
        self.order=np.argsort(-self.p,kind='stable');s=self.p[self.order];self.start=np.r_[0,np.flatnonzero(s[1:]!=s[:-1])+1];self.sy=self.y[self.order]
        q=np.clip(self.p,1e-15,1-1e-15);self.sq=(self.y-self.p)**2;self.ll=-(self.y*np.log(q)+(1-self.y)*np.log1p(-q))
    def metrics(self,weight):
        sw=weight[self.order];pos=np.add.reduceat(sw*self.sy,self.start);neg=np.add.reduceat(sw*(1-self.sy),self.start)
        tp=np.cumsum(pos);fp=np.cumsum(neg);P=tp[-1];N=fp[-1]
        if P<=0 or N<=0:raise ValueError('single class')
        # Pairwise concordance with half credit for ties; weighted AP by recall increment.
        auc=np.sum(neg*(tp-.5*pos))/(P*N)
        precision=np.divide(tp,tp+fp,out=np.zeros_like(tp),where=(tp+fp)>0)
        return np.array([auc,np.sum(pos*precision)/P,np.average(self.sq,weights=weight),np.average(self.ll,weights=weight)])

def point(y,p):return dict(zip(METRICS,OrderedScores(y,p).metrics(np.ones(len(y)))))

def gate_scores(ctx,scores,ref02,ref03,ref04,out=None):
    rows=[]
    for src,p in scores.items():
        c=ctx[src,24];co=c['cohort'];y=c['y']
        checks=[('lr_h6',ref02,'static6_integrated'),('lr_h24',ref02,'integrated_lr'),('rf_h6',ref03,'static6_random_forest'),('rf_h24',ref03,'random_forest'),('xgb_h6',ref03,'static6_xgboost'),('xgb_h24',ref03,'xgboost'),('lr_refit_h24',ref04,'landmark_specific_lr')]
        for tag,df,name in checks:
            r=df[(df.cohort==co)&(df.landmark_h==24)&(df.model==name)]
            if len(r)!=1:raise RuntimeError('PRIOR_SCORE_GRID')
            r=r.iloc[0];obs=point(y,p[tag]);obs['mean_pred_risk']=float(p[tag].mean());mean_col='mean_pred_risk' if 'mean_pred_risk' in r.index else 'mean_predicted_risk'
            for metric,reference in [(k,r[k]) for k in ('auroc','auprc','brier')]+[('mean_pred_risk',r[mean_col])]+([(k,r[k]) for k in ('n','events')] if 'n' in r.index else []):
                current={'n':len(y),'events':int(y.sum()),**obs}[metric];delta=abs(float(current)-float(reference));tol=0 if metric in ('n','events') else w.TOL
                rows.append(dict(cohort=co,score=tag,metric=metric,reference=float(reference),current=float(current),absolute_difference=delta,tolerance=tol,status='PASS' if np.isfinite(delta) and delta<=tol else 'FAIL'))
    if out is not None:pd.DataFrame(rows).to_csv(out/'wave05_prior_score_gate.csv',index=False)
    if not all(r['status']=='PASS' for r in rows):raise RuntimeError('PRIOR_SCORE_DRIFT')
    return rows

def contrasts(lane):
    if lane=='A':return {f'{k}_{b}_minus_{a}':{f'{k}_h{b}':1,f'{k}_h{a}':-1} for k in MODELS for a,b in zip(HOURS[:-1],HOURS[1:])}
    if lane=='B':
        result={}
        for k in MODELS:
            A,B,C,D=[f'{k}_{s}' for s in ('h6','vital','lab','h24')]
            for name,weights in [('vital_first',{B:1,A:-1}),('lab_first',{C:1,A:-1}),('vital_after_lab',{D:1,C:-1}),('lab_after_vital',{D:1,B:-1}),('interaction',{D:1,B:-1,C:-1,A:1})]:result[f'{k}_{name}']=weights
        return result
    if lane=='C':return {'lr_refit_on_stale':{'lr_refit_h6':1,'lr_h6':-1},'lr_refresh_with_refit':{'lr_refit_h24':1,'lr_refit_h6':-1},'lr_state_model_interaction':{'lr_refit_h24':1,'lr_refit_h6':-1,'lr_h24':-1,'lr_h6':1}}
    raise ValueError('unknown lane')

def lane_inference(ctx,scores,lane,n):
    specs=contrasts(lane);names=sorted({s for terms in specs.values() for s in terms});matrix=np.array([[terms.get(k,0) for k in names] for terms in specs.values()]);rows=[];ci=[]
    for j,src in enumerate(('mimic','eicu')):
        c=ctx[src,24];y=c['y'];p=scores[src];ops=[OrderedScores(y,p[k]) for k in names];full=np.stack([o.metrics(np.ones(len(y))) for o in ops]);obs=matrix@full
        for k,m in zip(names,full):
            cal=w.calibration(y,p[k]);rows.append(dict(cohort=c['cohort'],landmark_h=24,score=k,n=len(y),events=int(y.sum()),**dict(zip(METRICS,map(float,m))),mean_predicted_risk=float(p[k].mean()),**{a:cal[a] for a in ('cal_slope','cal_intercept','calibration_in_large')}))
        _,inv=np.unique(np.asarray(c['groups'],dtype=str),return_inverse=True);nc=int(inv.max())+1;rng=np.random.default_rng(w.SEED+8500+100*ord(lane)+j);draws=[]
        for i in range(n):
            wt=np.bincount(rng.integers(nc,size=nc),minlength=nc)[inv].astype(float)
            if wt[y==1].sum()==0 or wt[y==0].sum()==0:continue
            draws.append(matrix@np.stack([o.metrics(wt) for o in ops]))
            if (i+1)%200==0:print(lane,src,'bootstrap',i+1,'/',n,flush=True)
        if len(draws)<.9*n:raise RuntimeError('INSUFFICIENT_BOOTSTRAP')
        b=np.stack(draws);sd=b[:,:,0].std(axis=0,ddof=1);nonzero=sd>1e-14
        # Joint max standardized centered bootstrap errors; Bonferroni over six fixed families.
        maxz=np.max(np.abs((b[:,:,0][:,nonzero]-obs[:,0][nonzero])/sd[nonzero]),axis=1) if nonzero.any() else np.zeros(len(b))
        critical=float(np.quantile(maxz,1-.05/FAMILIES,method='higher'))
        for i,name in enumerate(specs):
            for k,metric in enumerate(METRICS):
                low,high=np.quantile(b[:,i,k],[.025,.975]);v=float(obs[i,k]);r=dict(cohort=c['cohort'],landmark_h=24,contrast=name,metric=metric,delta=v,ci_low=float(low),ci_high=float(high),valid_replicates=len(b),adjusted_low=None,adjusted_high=None,adjustment='NONE_SECONDARY_EXPLORATORY')
                if metric=='auroc':r.update(adjusted_low=v-critical*float(sd[i]),adjusted_high=v+critical*float(sd[i]),adjustment='MAX_STANDARDIZED_BOOTSTRAP_BONFERRONI_6_FAMILIES')
                ci.append(r)
    return {f'wave05_{lane.lower()}_metrics':rows,f'wave05_{lane.lower()}_contrasts':ci}

def site_lane(data,ctx,scores,n):
    c=ctx['eicu',24];y=c['y'];p=scores['eicu'];d=data['eicu'].loc[c['mask']];h=d.hospital.astype('string').str.strip().replace('',pd.NA)
    # Fixed selected NEW contrasts; no re-bootstrap of prior site results.
    specs={k:v for k,v in contrasts('A').items() if '_24_minus_18' in k}
    specs.update({k:v for k,v in contrasts('B').items() if k.endswith(('_vital_first','_lab_first','_interaction'))})
    specs.update({'lr_state_model_interaction':contrasts('C')['lr_state_model_interaction']})
    names=sorted({s for terms in specs.values() for s in terms});m=np.array([[terms.get(k,0) for k in names] for terms in specs.values()]);values=[]
    for _,loc in h.dropna().groupby(h.dropna()).groups.items():
        mask=d.index.isin(loc);yy=y[mask]
        if not w.enough(yy):continue
        stats=[]
        for k in names:
            pp=p[k][mask];z=point(yy,pp);cal=w.calibration(yy,pp);stats.append([*z.values(),cal['cal_slope'],cal['calibration_in_large']])
        values.append(m@np.asarray(stats))
    rows=[];rng=np.random.default_rng(w.SEED+9500);ns=len(values)
    for i,name in enumerate(specs):
        for k,metric in enumerate((*METRICS,'cal_slope','calibration_in_large')):
            r=dict(contrast=name,metric=metric,status='SUPPRESSED' if ns<5 else 'DESCRIPTIVE_SITE_RESAMPLING',eligible_sites=None)
            if ns>=5:
                a=np.asarray(values)[:,i,k];sim=np.median(a[rng.integers(ns,size=(n,ns))],axis=1)
                r.update(eligible_sites=ns,median=float(np.median(a)),p25=float(np.quantile(a,.25)),p75=float(np.quantile(a,.75)),site_median_ci_low=float(np.quantile(sim,.025)),site_median_ci_high=float(np.quantile(sim,.975)))
            rows.append(r)
    return {'wave05_d_site_distribution':rows}

def validate_lane(lane,result,n):
    if lane=='D':
        rows=result['wave05_d_site_distribution']
        if len(rows)!=78 or len({(r['contrast'],r['metric']) for r in rows})!=78:raise RuntimeError('SITE_GRID')
        for r in rows:
            if r['status']=='SUPPRESSED':
                if r['eligible_sites'] is not None or 'median' in r:raise RuntimeError('SITE_SUPPRESSION')
            elif r['status']!='DESCRIPTIVE_SITE_RESAMPLING' or r['eligible_sites']<5 or not all(np.isfinite(r[k]) for k in ('median','p25','p75','site_median_ci_low','site_median_ci_high')):raise RuntimeError('SITE_FINITE')
        return
    k=lane.lower();spec=contrasts(lane);names={s for terms in spec.values() for s in terms};rows=result[f'wave05_{k}_metrics'];ci=result[f'wave05_{k}_contrasts']
    expected={(c,s) for c in ('internal','external') for s in names};look={(r['cohort'],r['score']):r for r in rows}
    if len(rows)!=len(expected) or set(look)!=expected:raise RuntimeError('METRIC_GRID')
    for r in rows:
        if not all(np.isfinite(r[f]) for f in (*METRICS,'mean_predicted_risk','cal_slope','cal_intercept','calibration_in_large')):raise RuntimeError('METRIC_FINITE')
    for c in ('internal','external'):
        if len({(r['n'],r['events']) for r in rows if r['cohort']==c})!=1:raise RuntimeError('RISK_SET_DRIFT')
    expected_ci={(c,s,m) for c in ('internal','external') for s in spec for m in METRICS}
    if len(ci)!=len(expected_ci) or {(r['cohort'],r['contrast'],r['metric']) for r in ci}!=expected_ci:raise RuntimeError('CONTRAST_GRID')
    for r in ci:
        fields=('delta','ci_low','ci_high')+(('adjusted_low','adjusted_high') if r['metric']=='auroc' else ())
        if not all(np.isfinite(r[f]) for f in fields) or r['ci_low']>r['ci_high'] or not .9*n<=r['valid_replicates']<=n:raise RuntimeError('CONTRAST_FINITE')
        want=sum(v*look[r['cohort'],s][r['metric']] for s,v in spec[r['contrast']].items())
        if abs(r['delta']-want)>1e-10:raise RuntimeError('CONTRAST_RECONCILIATION')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('project','db','prior02','prior03','prior04','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--threads',type=int,default=4);ap.add_argument('--bootstrap',type=int,default=1000);a=ap.parse_args()
    if a.threads not in range(1,5) or a.bootstrap!=1000:ap.error('threads 1–4; fixed protocol requires 1000 draws')
    root=a.project.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise RuntimeError('USE_NEW_OUTPUT_DIRECTORY')
    stage='ADMISSION';completed=[]
    warnings.filterwarnings('ignore',message=r"'penalty' was deprecated in version 1\.8.*",category=FutureWarning,module=r'sklearn\.linear_model\._logistic')
    try:
        if not a.db.is_file():raise FileNotFoundError('DB_MISSING')
        locks,r02,r03,r04=admission(root,a.prior02,a.prior03,a.prior04);protocol_sha=w.sha(root/PROTOCOL)
        if protocol_sha!=PROTOCOL_SHA:raise RuntimeError('PROTOCOL_CHANGED')
        stage='EXTRACTION';data,_,counts=w.extract(root,a.db,1);pd.DataFrame(counts).to_csv(out/'wave05_cohort_counts.csv',index=False)
        stage='REFERENCE';train,y6,ctx,base=w.prepare(data);w.gate(base,pd.read_csv(root/'outputs/stage8b_availability_aware/stage8b_metrics.csv').query("scenario=='exclude'"),out)
        stage='SCORE_REPLAY'
        with threadpool_limits(limits=1):
            scores,training=scores24(data,train,y6,ctx);gate_scores(ctx,scores,r02,r03,r04,out);w.write_json(out/'wave05_refit_training.json',training)
            print('REFERENCE_AND_SCORE_GATES PASS',flush=True);stage='NEW_LANES'
            with ThreadPoolExecutor(max_workers=a.threads) as pool:
                tasks={pool.submit(lane_inference,ctx,scores,k,a.bootstrap):k for k in 'ABC'};tasks[pool.submit(site_lane,data,ctx,scores,a.bootstrap)]='D'
                for f in as_completed(tasks):
                    result=f.result();validate_lane(tasks[f],result,a.bootstrap)
                    for name,rows in result.items():pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
                    completed.append(tasks[f]);print('LANE',tasks[f],'COMPLETE',flush=True)
        if set(completed)!=set('ABCD'):raise RuntimeError('LANE_INCOMPLETE')
        w.write_json(out/'manifest.json',dict(status='JKMS_WAVE05_EXPLORATORY_COMPLETE_REVIEW_REQUIRED',completed_lanes=sorted(completed),runner_sha256=w.sha(Path(__file__)),protocol_sha256=protocol_sha,input_locks=locks,prior02_sha256=w3.PRIOR_SHA,prior03_sha256=w4.SHA03,prior04_sha256=wa.SHA04,seed=w.SEED,bootstrap=a.bootstrap,db_size_bytes=a.db.stat().st_size,db_content_sha256=None,read_only_db=True,patient_level_export=False,independent_validation=False,submission_ready=False,outputs_sha256={p.name:w.sha(p) for p in out.iterdir() if p.is_file()}))
    except Exception as e:
        w.write_json(out/'failure_manifest.json',dict(status='FAIL_CLOSED_NOT_ACCEPTED',stage=stage,error_type=type(e).__name__,completed_lanes=completed,patient_level_export=False,submission_ready=False));raise
    print('COMPLETE — aggregate review required',flush=True)

PROTOCOL_SHA='f22b8487acb757ed31eee9a01d2d80740620fc3043506a452cee7b4a0462f3c4'
if __name__=='__main__':main()
